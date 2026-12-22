"""Explain the predictions of LYNX-ECG checkpoints on the exams of one graph HDF5.

``--analyses`` picks among the analyses of ``lynx_ecg.explain.analyses``. Several ``--ckpt``
seeds score the same exams. Work that does not depend on the model runs once per exam, and the
``aggregate`` section summarises the seeds with exam-level bootstrap intervals. Thresholds come
from the checkpoints (or a fixed 0.5); nothing is tuned on the evaluated dataset.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections.abc import Iterator, Mapping, Sequence
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import torch
from rich.console import Console
from rich.table import Table

from lynx_ecg.evaluation.predict import open_checkpoint, resolve_device
from lynx_ecg.explain import aggregate, attribution
from lynx_ecg.explain.analyses import ANALYSES, ExamContext, SeedExam, SeedModel, exam_record
from lynx_ecg.explain.regions import EXPECTED_REGION
from lynx_ecg.training.dataset import ExamGraphDataset
from lynx_ecg.training.graph_file import GraphFile

HELD_OUT_SOURCES = frozenset({"codetest", "ptbxl"})


def _positive_floats(text: str) -> tuple[float, ...]:
    try:
        values = tuple(float(v) for v in text.split(",") if v.strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc
    if not values or any(not math.isfinite(v) or v <= 0 for v in values):
        raise argparse.ArgumentTypeError(f"expected positive comma-separated numbers: {text!r}")
    return values


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--ckpt",
        required=True,
        type=Path,
        nargs="+",
        action="extend",
        help="One or more seed checkpoints (repeat the flag or list several paths).",
    )
    p.add_argument("--dataset", required=True, type=Path)
    p.add_argument("--analyses", default=",".join(ANALYSES), help="default: %(default)s")
    p.add_argument("--exam-ids", type=Path, default=None)
    p.add_argument("--exam-start", type=int, default=0)
    p.add_argument("--exam-end", type=int, default=None)
    p.add_argument("--limit", type=int, default=None, help="default: 10 exams, 0 for all")
    p.add_argument("--positives-only", action="store_true")
    p.add_argument("--include-negatives", action="store_true")
    p.add_argument("--ig-steps", type=int, default=32)
    p.add_argument("--ig-baseline-dataset", type=Path, default=None)
    p.add_argument("--time-baseline", choices=("contracted", "median"), default="contracted")
    p.add_argument("--threshold-mode", choices=("ckpt", "fixed05"), default="ckpt")
    p.add_argument("--delineation", choices=("fixed", "prominence", "both"), default="fixed")
    p.add_argument(
        "--availability", choices=("beat_complete", "per_region", "both"), default="beat_complete"
    )
    p.add_argument("--rate-bpms", type=_positive_floats, default=(40, 50, 60, 80, 100, 120))
    p.add_argument("--segment-factors", type=_positive_floats, default=(0.75, 1.25, 1.5))
    p.add_argument("--bootstrap-resamples", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    p.add_argument("--output", type=Path, default=None)
    p.add_argument(
        "--records-jsonl",
        type=Path,
        default=None,
        help="Stream per-(exam, seed) records as compact JSONL and omit inline 'exams' from --output.",
    )
    p.add_argument(
        "--resume",
        action="store_true",
        help="Skip (exam_id, seed_index) records already present in --records-jsonl.",
    )
    args = p.parse_args(argv)
    args.rate_bpms = tuple(sorted({float(b) for b in args.rate_bpms}))
    args.analyses = tuple(a.strip() for a in args.analyses.split(",") if a.strip())
    if unknown := set(args.analyses) - set(ANALYSES):
        p.error(f"unknown analyses {sorted(unknown)}")
    if args.bootstrap_resamples < 1:
        p.error("--bootstrap-resamples must be >= 1")
    if args.exam_start < 0:
        p.error("--exam-start must be >= 0")
    if args.exam_end is not None and args.exam_end <= args.exam_start:
        p.error("--exam-end must be > --exam-start")
    if args.limit is None:
        ranged = args.exam_start > 0 or args.exam_end is not None or args.exam_ids is not None
        args.limit = 0 if ranged else 10
    if args.resume and args.records_jsonl is None:
        p.error("--resume requires --records-jsonl")
    return args


def _open_seeds(
    args: argparse.Namespace, device: torch.device
) -> tuple[ExamGraphDataset, list[SeedModel]]:
    exam_ids = args.exam_ids.read_text().split() if args.exam_ids is not None else None
    opened = [open_checkpoint(path, args.dataset, device, exam_ids=exam_ids) for path in args.ckpt]
    first, model, dataset = opened[0]
    for other, other_model, other_dataset in opened[1:]:
        if other.data.representation != first.data.representation:
            raise ValueError("all --ckpt seeds must share one subgraph representation")
        if other_model.hparams != model.hparams:
            raise ValueError("all --ckpt seeds must share one model configuration")
        if not np.array_equal(other_dataset.exams, dataset.exams):
            raise ValueError("all --ckpt seeds must score the same exams of --dataset")
    fixed = np.full(model.num_classes, 0.5)
    seeds = [
        SeedModel(
            index=i,
            ckpt=path,
            checkpoint=checkpoint,
            model=model,
            thresholds=fixed if args.threshold_mode == "fixed05" else checkpoint.thresholds,
        )
        for i, (path, (checkpoint, model, _)) in enumerate(zip(args.ckpt, opened, strict=True))
    ]
    if args.ig_baseline_dataset is not None:
        _attach_feature_medians(args, dataset.file, seeds)
    return dataset, seeds


def _dataset_source(path: Path) -> str:
    with h5py.File(path, "r") as h5:
        return str(h5.attrs["dataset_source"]).lower()


def _attach_feature_medians(
    args: argparse.Namespace, evaluated: GraphFile, seeds: Sequence[SeedModel]
) -> None:
    """Median-baseline features from training exams only, never from the evaluated ones."""
    path = args.ig_baseline_dataset
    if path.resolve() == args.dataset.resolve():
        raise ValueError(f"--ig-baseline-dataset {path} is --dataset itself, which would leak")
    file = GraphFile.read(path)
    source = _dataset_source(path)
    if source in HELD_OUT_SOURCES:
        raise ValueError(f"--ig-baseline-dataset is from the held-out dataset_source {source!r}")
    if file.exam_ids_sha256 == evaluated.exam_ids_sha256:
        raise ValueError("--ig-baseline-dataset holds exactly the exams of --dataset")
    same_source = source == _dataset_source(args.dataset)
    cache: dict[bytes, torch.Tensor] = {}
    for seed in seeds:
        data = seed.checkpoint.data
        file.require_same_data(data.fingerprint, str(seed.ckpt))
        if data.split is None or not data.split.is_of(file):
            raise ValueError(f"--ig-baseline-dataset is not the training file of {seed.ckpt}")
        exams = np.sort(data.split.part("train", file))
        shared = np.intersect1d(file.exam_ids[exams], evaluated.exam_ids)
        if same_source and shared.size:
            raise ValueError(f"--ig-baseline-dataset shares {shared.size} exam(s) with --dataset")
        key = exams.tobytes()
        if key not in cache:
            dataset = ExamGraphDataset(file, exams, data.representation)
            cache[key] = attribution.estimate_feature_medians(dataset, seed=args.seed)
        seed.feature_medians = cache[key]


def _sanitize_json(obj: Any) -> Any:
    """NumPy values as Python ones and non-finite floats as ``None``."""
    if isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, Mapping):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_sanitize_json(v) for v in obj]
    return obj


def _dump_line(obj: Any) -> str:
    return json.dumps(obj, separators=(",", ":"), allow_nan=False) + "\n"


def _compact(record: dict[str, Any]) -> dict[str, Any]:
    """Without the interaction matrices, which no summary reads and which fill the RAM."""
    return {k: v for k, v in record.items() if k != "lead_interactions"}


# Options that both the summary and a resumed JSONL file record as given.
SETTINGS = (
    "analyses",
    "delineation",
    "availability",
    "threshold_mode",
    "time_baseline",
    "include_negatives",
    "rate_bpms",
    "segment_factors",
    "seed",
)


def _run_meta(args: argparse.Namespace) -> dict[str, Any]:
    """The settings a resumed JSONL file must share, as they read back from it."""
    baseline = args.ig_baseline_dataset
    return _sanitize_json(
        {name: getattr(args, name) for name in SETTINGS}
        | {
            "version": 1,
            "ckpts": [str(c.resolve()) for c in args.ckpt],
            "dataset": str(args.dataset.resolve()),
            "ig_steps": args.ig_steps,
            "ig_baseline_dataset": None if baseline is None else str(baseline.resolve()),
        }
    )


def _resume(
    path: Path, meta: Mapping[str, Any], exam_ids: set[str]
) -> dict[tuple[str, int], dict[str, Any]]:
    """Finished records of the selected exams; a half-written last line is cut off."""
    done: dict[tuple[str, int], dict[str, Any]] = {}
    if not path.exists():
        return done
    lines = path.read_bytes().splitlines(keepends=True)
    offset = 0
    for number, raw in enumerate(lines):
        try:
            record = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            if number < len(lines) - 1:
                raise ValueError(f"{path}: corrupted JSONL line {number + 1}") from exc
            os.truncate(path, offset)
            break
        offset += len(raw)
        if number == 0:
            saved = record.get("_meta", {})
            if differs := [k for k, v in meta.items() if saved.get(k) != v]:
                raise ValueError(f"--resume: {path} was written with other {differs}")
        elif record["exam_id"] in exam_ids:
            done.setdefault((record["exam_id"], record["seed_index"]), _compact(record))
    return done


def _summary(
    args: argparse.Namespace,
    seeds: Sequence[SeedModel],
    class_names: Sequence[str],
    records: list[dict[str, Any]],
) -> dict[str, Any]:
    aggregator = aggregate.Aggregator(
        records,
        rate_bpms=args.rate_bpms,
        include_negatives=args.include_negatives,
        n_resamples=args.bootstrap_resamples,
        seed=args.seed,
    )
    statistics = aggregate.run_statistics(records)
    baseline = args.ig_baseline_dataset
    out: dict[str, Any] = {
        "ckpt": str(args.ckpt[0]),
        "ckpts": [str(c) for c in args.ckpt],
        "dataset": str(args.dataset),
        **{name: getattr(args, name) for name in SETTINGS},
        "n_exams": statistics.pop("n_exams"),
        "n_seeds": len(seeds),
        "n_records": len(records),
        "thresholds": {
            str(s.ckpt): dict(zip(class_names, s.thresholds.tolist(), strict=True)) for s in seeds
        },
        **statistics,
        "ig_baseline_dataset": None if baseline is None else str(baseline),
        "ig_baseline_train_part_only": None if baseline is None else True,
        "bootstrap_resamples": args.bootstrap_resamples,
        "records_jsonl": None if args.records_jsonl is None else str(args.records_jsonl),
        "aggregate": aggregator.summary(args.analyses),
    }
    if args.records_jsonl is None:
        out["exams"] = records
    return out


def _format_ci(ci: Mapping[str, Any] | None, fmt: str = "{:.3f}") -> str:
    if ci is None or ci["point"] is None:
        return "n/a"
    band = ""
    if ci["lo"] is not None and ci["hi"] is not None:
        band = f" [{fmt.format(ci['lo'])}, {fmt.format(ci['hi'])}]"
    return f"{fmt.format(ci['point'])}{band} (n={ci['n_exams']})"


def _format_verdicts(roles: Mapping[str, Mapping[str, Any]]) -> str:
    parts = []
    for role, s in roles.items():
        rate = s["expected_leads_rate"]
        percent = "" if rate is None else f" ({rate:.0%})"
        parts.append(
            f"{role} {s['expected_leads_correct']}/{s['n_correct']}{percent}, "
            f"strict {s['strict_all_seed_exams']}/{s['n_exams']}"
        )
    return " | ".join(parts)


# Summary numbers printed as errors, when the run measured them.
ERRORS = (
    ("Mean IG completeness gap", "mean_ig_completeness_gap"),
    ("Mean IG median-baseline gap", "mean_ig_feature_median_completeness_gap"),
    ("Mean time/amp IG completeness", "mean_node_time_completeness_gap"),
)
# Printed aggregates: path in the "aggregate" section ("*" is every key), row label from the
# matched keys, how the value is written, and whether a missing value still gets a row.
ROWS = (
    (
        "regional/*/*",
        lambda variant, c: f"{c} {EXPECTED_REGION[c].upper()} leads ({variant})",
        _format_verdicts,
        False,
    ),
    (
        "rhythm/rate_crossings/*/*/*/crossing",
        "{} {} {} crossing (bpm)".format,
        partial(_format_ci, fmt="{:.1f}"),
        False,
    ),
    ("lead_single_lead_sufficiency/*", "{} single-lead sufficiency".format, _format_ci, True),
    ("faithfulness/lead/spearman_rho", "Lead attention-Shapley Spearman".format, _format_ci, False),
)


def _matches(tree: Any, path: Sequence[str], keys: tuple[str, ...] = ()) -> Iterator[tuple]:
    """``(keys matched by "*", value)`` of every entry of ``tree`` at ``path``."""
    if not path:
        yield keys, tree
        return
    head, *rest = path
    for key, value in tree.items() if head == "*" else [(head, tree.get(head))]:
        if value is not None or not rest:
            yield from _matches(value, rest, (*keys, key) if head == "*" else keys)


def _print_summary(summary: dict[str, Any]) -> None:
    table = Table(title="LYNX-ECG Explainability Summary", header_style="bold cyan")
    table.add_column("Metric")
    table.add_column("Value", justify="right")
    table.add_row("Exams x seeds", f"{summary['n_exams']} x {summary['n_seeds']}")
    table.add_row(
        "Thresholds / delineation", f"{summary['threshold_mode']} / {summary['delineation']}"
    )
    if summary["n_delineation_failures"]:
        table.add_row("[red]Delineation failures[/red]", str(summary["n_delineation_failures"]))
    table.add_row("Max timeline logit parity", f"{summary['max_timeline_logit_parity']:.2e}")
    if summary["max_lead_factorization_gap"] is not None:
        table.add_row(
            f"Max lead factorization gap ({summary['lead_factorization_exams_checked']}r/"
            f"{summary['lead_factorization_coalitions_checked']}c)",
            f"{summary['max_lead_factorization_gap']:.2e}",
        )
    for label, key in ERRORS:
        if summary[key] is not None:
            table.add_row(label, f"{summary[key]:.2e}")
    for path, label, show, keep_missing in ROWS:
        for keys, value in _matches(summary["aggregate"], path.split("/")):
            if value is not None or keep_missing:
                table.add_row(label(*keys), show(value))
    Console().print(table)


def _positions(labels: np.ndarray, args: argparse.Namespace) -> list[int]:
    chosen = list(range(len(labels)))
    if args.positives_only:
        chosen = np.flatnonzero(labels.sum(axis=1) > 0).tolist()
    chosen = chosen[args.exam_start : args.exam_end]
    if args.limit > 0:
        chosen = chosen[: args.limit]
    if not chosen:
        raise ValueError("No exams matched the selection criteria")
    return chosen


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    device = resolve_device(args.device)
    with ExitStack() as stack:
        dataset, seeds = _open_seeds(args, device)
        h5 = stack.enter_context(h5py.File(args.dataset, "r"))
        positions = _positions(dataset.labels, args)
        exam_ids = dataset.file.exam_ids[dataset.exams[positions]].tolist()

        done: dict[tuple[str, int], dict[str, Any]] = {}
        stream = None
        if args.records_jsonl is not None:
            args.records_jsonl.parent.mkdir(parents=True, exist_ok=True)
            meta = _run_meta(args)
            if args.resume:
                done = _resume(args.records_jsonl, meta, set(exam_ids))
            mode = "a" if args.resume else "w"
            stream = stack.enter_context(args.records_jsonl.open(mode, encoding="utf-8"))
            if stream.tell() == 0:
                stream.write(_dump_line({"_meta": meta}))
                stream.flush()

        records = list(done.values())
        for pos, exam_id in zip(positions, exam_ids, strict=True):
            pending = [s for s in seeds if (exam_id, s.index) not in done]
            if not pending:
                continue
            ctx = ExamContext(args, dataset, h5, pos, device)
            for seed in pending:
                record = _sanitize_json(exam_record(SeedExam(ctx, seed), args.analyses))
                if stream is not None:
                    stream.write(_dump_line(record))
                    stream.flush()
                    record = _compact(record)
                records.append(record)

    summary = _sanitize_json(_summary(args, seeds, dataset.file.class_names, records))
    _print_summary(summary)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
