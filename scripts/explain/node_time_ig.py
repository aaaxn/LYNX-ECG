"""Integrated Gradients over node time and node amplitude, by beat region.

For every positive exam of each class, attribute the class logit to the time of each
node and to its amplitude (:mod:`explain.node_time`), on one straight path from a
baseline with every node of a beat at the beat's median node time and every
amplitude at the training median. Each node falls in the PR, QRS or ST-T window of
the regional readout by its stored time from the R peak. The run step writes one
JSON per checkpoint; the summary step prints the shares of each variable's total
|attribution| in each window, as the median over exams, then mean and range over
seeds.

Usage:
    uv run python scripts/explain/node_time_ig.py run --run 0=CKPT --dataset CODETEST.h5 \
        --baseline-dataset CODE100.h5 --output OUT [--random-weights]
    uv run python scripts/explain/node_time_ig.py summary --dataset CODETEST.h5 OUT/*.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import h5py
import numpy as np
import torch
from ig_region_lift import empirical_feature_median
from torch_geometric.data import Batch

from cli.run_arguments import seed_path_type
from explain.controls import random_weight_model
from explain.node_time import (
    beat_median_times,
    integrated_gradients,
    model_inputs,
    node_variables,
)
from explain.timeline import TimelineSource, to_data
from models.axial import REGION_WINDOWS_S
from training.inference import batch_to_forward_kwargs, load_checkpoint_and_dataset

REGIONS = ("pr", "qrs", "st_t")
EXPECTED = {"1dAVb": "pr", "RBBB": "qrs", "LBBB": "qrs"}


def region_sums(attr: torch.Tensor, rpeak_t: torch.Tensor) -> dict[str, float]:
    out = {}
    for name, (lo, hi) in zip(REGIONS, REGION_WINDOWS_S, strict=True):
        out[name] = float(attr.abs()[(rpeak_t >= lo) & (rpeak_t < hi)].sum())
    out["total"] = float(attr.abs().sum())
    return out


def run(args: argparse.Namespace) -> None:
    dataset_path = args.dataset.resolve()
    amp_col = 0
    median_amp = float(
        empirical_feature_median(args.baseline_dataset, sample_nodes=1_000_000, seed=0)[amp_col]
    )
    bundle = load_checkpoint_and_dataset(args.run.path.resolve(), dataset_path, torch.device("cpu"))
    with bundle, h5py.File(dataset_path, "r") as h5:
        source = TimelineSource(h5)
        assert source.node_features[amp_col] == "amplitude"
        classes = list(bundle.meta.class_names)
        model = bundle.model
        if args.random_weights:
            model = random_weight_model(model, args.run.seed)
        exams = sorted(
            {
                int(e)
                for c in args.classes
                for e in np.flatnonzero(source.labels[:, classes.index(c)])
            }
        )
        records = []
        for e in exams:
            v = node_variables(source.exam(e))
            with torch.no_grad():
                stored = batch_to_forward_kwargs(Batch.from_data_list([bundle.dataset[e]]))
                f_stored = model(**stored).logits[0]
                f_path = model(**model_inputs(v, v.node_t, v.amp)).logits[0]
            t_base = beat_median_times(v)
            a_base = torch.full_like(v.amp, median_amp)
            with torch.no_grad():
                f_live_base = model(**model_inputs(v, t_base, a_base)).logits[0]
            rpeak_t = v.inputs["node_rpeak_t"]
            for c in args.classes:
                k = classes.index(c)
                if not source.labels[e, k]:
                    continue
                start = time.process_time()
                ig = integrated_gradients(
                    model,
                    v,
                    t_base,
                    a_base,
                    k,
                    args.steps,
                    args.micro_batch,
                    args.rtol,
                    args.max_gradients,
                )
                records.append(
                    {
                        "exam": e,
                        "class": c,
                        "n_nodes": int(v.node_t.shape[0]),
                        "identity_abs_err": float((f_path - f_stored).abs().max()),
                        "f_input": ig.f_input,
                        "f_baseline": ig.f_baseline,
                        "quadrature_miss": ig.quadrature_miss,
                        "gradients": ig.gradients,
                        "f_baseline_live_windows": float(f_live_base[k]),
                        "time_sum": float(ig.time.sum()),
                        "amp_sum": float(ig.amp.sum()),
                        "ig_time": region_sums(ig.time, rpeak_t),
                        "ig_amp": region_sums(ig.amp, rpeak_t),
                        "gxd_time": region_sums(ig.time_grad_x_delta, rpeak_t),
                        "gxd_amp": region_sums(ig.amp_grad_x_delta, rpeak_t),
                        "cpu_s": time.process_time() - start,
                    }
                )
                print(e, c, ig.gradients, f"{records[-1]['cpu_s']:.0f}s", flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    prefix = "random_seed" if args.random_weights else "seed"
    (args.output / f"{prefix}{args.run.seed}_{'-'.join(args.classes)}.json").write_text(
        json.dumps(
            {
                "seed": args.run.seed,
                "random_weights": args.random_weights,
                "steps": args.steps,
                "median_amplitude": median_amp,
                "records": records,
            }
        )
    )


def exam_shares(r: dict, kind: str) -> dict[str, float]:
    out = {}
    for var in ("time", "amp"):
        sums = r[f"{kind}_{var}"]
        for region in REGIONS:
            out[f"{var}_{region}"] = sums[region] / sums["total"]
    for region in REGIONS:
        out[f"ratio_{region}"] = r[f"{kind}_time"][region] / r[f"{kind}_amp"][region]
    return out


def summary(args: argparse.Namespace) -> None:
    merged: dict[tuple[bool, int], dict] = {}
    for path in args.results:
        part = json.loads(path.read_text())
        key = (part["random_weights"], part["seed"])
        merged.setdefault(key, {**part, "records": []})["records"].extend(part["records"])
    runs = [merged[k] for k in sorted(merged)]
    exams = sorted({r["exam"] for run_ in runs for r in run_["records"]})
    with h5py.File(args.dataset, "r") as h5:
        source = TimelineSource(h5)
        rpeak_t = {e: to_data(source.exam(e)).node_rpeak_t for e in exams}
    node_share = {e: region_sums(torch.ones_like(t), t) for e, t in rpeak_t.items()}
    print("## Checks\n")
    print(
        "| weights | seed | exam-class pairs | identity max abs err | worst IG completeness "
        "| median gradients | median readout-window term |"
    )
    print("|---|---|---|---|---|---|---|")
    for run_ in runs:
        recs = run_["records"]
        complete = [
            abs(r["time_sum"] + r["amp_sum"] - (r["f_input"] - r["f_baseline"]))
            / abs(r["f_input"] - r["f_baseline"])
            for r in recs
        ]
        window = [
            abs(r["f_baseline"] - r["f_baseline_live_windows"])
            / abs(r["f_input"] - r["f_baseline_live_windows"])
            for r in recs
        ]
        print(
            f"| {'random' if run_['random_weights'] else 'trained'} | {run_['seed']} | "
            f"{len(recs)} | {max(r['identity_abs_err'] for r in recs):.2e} | "
            f"{max(complete) * 100:.2f}% | {np.median([r['gradients'] for r in recs]):.0f} | "
            f"{np.median(window) * 100:.1f}% |"
        )
    for kind, title in (("ig", "Integrated Gradients"), ("gxd", "gradient x (input - baseline)")):
        print(f"\n## {title}: share of |attribution| per window, mean (range) over seeds\n")
        print(
            "| weights | class | n | region | node share | time share | amplitude share "
            "| time/amplitude |"
        )
        print("|---|---|---|---|---|---|---|---|")
        for weights in (False, True):
            chosen = [r for r in runs if r["random_weights"] == weights]
            if not chosen:
                continue
            classes = list(dict.fromkeys(r["class"] for r in chosen[0]["records"]))
            for c in classes:
                per_seed = []
                for run_ in chosen:
                    shares = [exam_shares(r, kind) for r in run_["records"] if r["class"] == c]
                    per_seed.append(
                        {k: float(np.median([s[k] for s in shares])) for k in shares[0]}
                    )
                members = [r["exam"] for r in chosen[0]["records"] if r["class"] == c]
                for region in REGIONS:
                    nodes = np.median(
                        [node_share[e][region] / node_share[e]["total"] for e in members]
                    )
                    cells = [f"{nodes:.3f}"]
                    for key in (f"time_{region}", f"amp_{region}", f"ratio_{region}"):
                        vals = np.array([s[key] for s in per_seed])
                        cells.append(f"{vals.mean():.3f} ({vals.min():.3f}-{vals.max():.3f})")
                    mark = " *" if EXPECTED.get(c) == region else ""
                    print(
                        f"| {'random' if weights else 'trained'} | {c} | {len(members)} | {region}{mark} | "
                        + " | ".join(cells)
                        + " |"
                    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run")
    r.add_argument("--run", required=True, type=seed_path_type("SEED=CHECKPOINT"))
    r.add_argument("--dataset", type=Path, required=True)
    r.add_argument("--baseline-dataset", type=Path, required=True)
    r.add_argument("--classes", nargs="+", default=["1dAVb", "RBBB", "LBBB", "SB", "ST", "AF"])
    r.add_argument("--steps", type=int, default=64)
    r.add_argument("--micro-batch", type=int, default=16)
    r.add_argument("--rtol", type=float, default=0.01)
    r.add_argument("--max-gradients", type=int, default=2048)
    r.add_argument("--random-weights", action="store_true")
    r.add_argument("--output", type=Path, required=True)
    s = sub.add_parser("summary")
    s.add_argument("--dataset", type=Path, required=True)
    s.add_argument("results", nargs="+", type=Path)
    args = p.parse_args()
    run(args) if args.command == "run" else summary(args)


if __name__ == "__main__":
    main()
