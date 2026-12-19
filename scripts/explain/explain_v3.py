"""Native LYNX v3 explainability CLI over compact_nodes_v2 datasets and checkpoints.

Tier 1 reproduces the v1 paper audits (attention, IG, exact PR/QRS/T Shapley with
fixed or Prominence-delineated windows, rhythm and rate counterfactuals, segment
sweeps, 12-lead Shapley). Tier 2 adds the v3 mechanistic audits (time/amplitude
IG, lead interactions, attention faithfulness, pathway ablations and rhythm
swaps). Several ``--ckpt`` seeds score the same exams; model-independent work
(timelines, delineation, counterfactual edits) runs once per exam, and the
``aggregate`` section summarises the seeds with exam-level bootstrap intervals.
Thresholds come from the checkpoints (or a fixed 0.5); nothing is tuned on the
evaluated dataset.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from functools import cached_property, partial
from pathlib import Path
from typing import Any, Literal

import h5py
import numpy as np
import torch
from rich.console import Console
from rich.table import Table
from torch_geometric.data import Batch

from dataset.raw_signal import load_preprocessed_exam_signal
from explain.attribution import estimate_feature_medians
from explain.attribution import integrated_gradients as node_ig
from explain.clinical_alignment import region_alignment, region_node_mask, region_window
from explain.coalition import (
    CoalitionEvaluation,
    PreparedCoalitionState,
    exact_regional_shapley,
    factorial_effects,
    prepare_eight_state_deletions,
    score_eight_state_deletions,
)
from explain.delineation import (
    AvailabilityRule,
    ExamDelineation,
    delineate_exam,
    delineated_region_masks,
    fixed_common_support_masks,
    landmarks_array,
)
from explain.ecg_taxonomy import EXPECTED_REGION, MORPHOLOGY_CLASSES, TWELVE_LEAD_DISPLAY_NAMES
from explain.faithfulness import evaluate_lead_faithfulness, evaluate_regional_faithfulness
from explain.lead_game import (
    CANONICAL_TERRITORIES,
    RBBB_TERRITORIES,
    AttentionSummary,
    check_lead_factorization,
    coalition_table,
    exact_lead_shapley,
    extract_attention_summary,
    lead_interactions,
    lead_tokens,
    sample_coalition_masks,
)
from explain.node_time import (
    NodeVariables,
    beat_median_times,
    contracted_beat_times,
    node_variables,
    regional_time_amp_summary,
)
from explain.node_time import integrated_gradients as time_amp_ig
from explain.pathways import RHYTHM_SWAPS, evaluate_pathway_ablations, swap_rhythm_pathways
from explain.region_intervention import RegionNodeMasks, fixed_region_masks
from explain.stats import (
    crossing_bpm,
    exam_bootstrap_ci,
    regional_verdict_summary,
)
from explain.timeline import (
    EditResult,
    ExamTimeline,
    Segment,
    TimelineSource,
    equalize_rr,
    exact_node_coords,
    interval_preserving_rate,
    measured_heart_rate_bpm,
    measured_rr_cv,
    scale_segment_fixed_hr,
    shuffled_beats,
    template_beats,
    to_data,
    uniform_rate,
)
from models.hier_model import LynxECGModel
from training.checkpoint import (
    require_checkpoint_thresholds,
    resolve_split_record,
    resolve_subgraph_representation,
)
from training.dataset import ExamGraphDataset
from training.hdf5_meta import require_compatible_dataset
from training.inference import (
    CheckpointDatasetBundle,
    batch_to_forward_kwargs,
    load_checkpoint_and_dataset,
    resolve_device,
    single_exam_inputs,
)
from training.splits import PART_TRAIN, exam_id_order, exam_ids_sha256

ALL_ANALYSES = (
    "attention",
    "ig",
    "node_time",
    "region_shapley",
    "rhythm",
    "segment_sweep",
    "lead_shapley",
    "lead_interactions",
    "faithfulness",
    "pathways",
)
SEQUENCE_EDITS = ("shuffled", "template", "template_rr", "equalize_rr")
RATE_EDITS = ("uniform_rate", "interval_preserving_rate")
RATE_DIRECTIONS: dict[str, Literal["falling", "rising"]] = {"SB": "falling", "ST": "rising"}
RATE_CROSSING_WINDOWS: dict[str, tuple[float, float]] = {"SB": (40.0, 80.0), "ST": (80.0, 120.0)}
HELD_OUT_SOURCES = frozenset({"codetest", "ptbxl"})
SEGMENTS: tuple[Segment, ...] = ("pr", "qrs", "t")
LEAD_TERRITORIES = {"canonical": CANONICAL_TERRITORIES, "rbbb": RBBB_TERRITORIES}
LEAD_FAITHFULNESS_METRICS = (
    "spearman_rho",
    "top1_match",
    "top3_overlap",
    "deletion_auc_attn",
    "deletion_auc_shapley",
    "deletion_auc_random",
    "insertion_auc_attn",
    "insertion_auc_shapley",
    "insertion_auc_random",
)
REGIONAL_FAITHFULNESS_METRICS = (
    "mass_leader_agrees",
    "lift_leader_agrees",
    "spearman_rho_mass",
    "spearman_rho_lift",
)
Role = Literal["positive", "negative", "fallback"]


def _positive_floats(text: str) -> tuple[float, ...]:
    try:
        values = tuple(float(v) for v in text.split(",") if v.strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc
    if not values or any(not math.isfinite(v) or v <= 0 for v in values):
        raise argparse.ArgumentTypeError(f"expected positive comma-separated numbers: {text!r}")
    return values


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Native LYNX v3 explainability suite.")
    p.add_argument(
        "--ckpt",
        required=True,
        type=Path,
        nargs="+",
        action="extend",
        help="One or more seed checkpoints (repeat the flag or list several paths).",
    )
    p.add_argument("--dataset", required=True, type=Path)
    p.add_argument("--analyses", default=",".join(ALL_ANALYSES))
    p.add_argument("--exam-ids", type=Path, default=None)
    p.add_argument("--exam-start", type=int, default=0)
    p.add_argument("--exam-end", type=int, default=None)
    p.add_argument("--limit", type=int, default=None)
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
    args.segment_factors = tuple(float(f) for f in args.segment_factors)
    if args.bootstrap_resamples < 1:
        p.error("--bootstrap-resamples must be >= 1")
    if args.exam_start < 0:
        p.error("--exam-start must be >= 0")
    if args.exam_end is not None and args.exam_end <= args.exam_start:
        p.error("--exam-end must be > --exam-start")
    if args.limit is None:
        args.limit = (
            0
            if (args.exam_start > 0 or args.exam_end is not None or args.exam_ids is not None)
            else 10
        )
    if args.resume and args.records_jsonl is None:
        p.error("--resume requires --records-jsonl")
    return args


def _rules(availability: str) -> tuple[AvailabilityRule, ...]:
    return ("beat_complete", "per_region") if availability == "both" else (availability,)


def _rate_key(kind: str, bpm: float) -> str:
    return f"{kind}_{bpm:g}bpm"


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=np.float64)))


def _forward_kwargs(timeline: ExamTimeline, device: torch.device) -> dict[str, Any]:
    return batch_to_forward_kwargs(Batch.from_data_list([to_data(timeline)]).to(device))


@torch.no_grad()
def _logits(model: LynxECGModel, inputs: dict[str, Any]) -> np.ndarray:
    return model(**inputs).logits[0].double().cpu().numpy()


def _region_lifts(scores: torch.Tensor, masks: RegionNodeMasks) -> dict[str, float]:
    return {
        "pr": region_alignment(scores, masks.pr).lift,
        "qrs": region_alignment(scores, masks.qrs).lift,
        "t": region_alignment(scores, masks.t).lift,
    }


def _top_leads(
    values: np.ndarray, key: str, k: int = 3, present: np.ndarray | None = None
) -> list[dict[str, Any]]:
    mask = np.isfinite(values) if present is None else (np.isfinite(values) & present)
    valid = np.flatnonzero(mask)
    order = valid[np.argsort(-values[valid], kind="stable")][:k]
    return [{"lead": TWELVE_LEAD_DISPLAY_NAMES[int(li)], key: float(values[li])} for li in order]


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, Mapping):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _sanitize_json(obj.tolist())
    return obj


def _mean_finite(values: Sequence[float]) -> float | None:
    arr = [v for v in values if v is not None and math.isfinite(v)]
    return float(np.mean(arr)) if arr else None


@dataclass
class SeedModel:
    """One seed checkpoint with its active decision thresholds."""

    index: int
    ckpt: Path
    model: LynxECGModel
    thresholds: np.ndarray
    feature_medians: torch.Tensor | None = None
    feature_medians_train_part_only: bool | None = None

    def called(self, logits: np.ndarray) -> np.ndarray:
        return _sigmoid(logits) >= self.thresholds


def _thresholds(state: dict[str, Any], num_classes: int, mode: str) -> np.ndarray:
    if mode == "fixed05":
        return np.full(num_classes, 0.5)
    return require_checkpoint_thresholds(state, num_classes=num_classes)


def _check_same_contract(ref: CheckpointDatasetBundle, other: CheckpointDatasetBundle) -> None:
    if resolve_subgraph_representation(other.state) != resolve_subgraph_representation(ref.state):
        raise ValueError("all --ckpt seeds must share one subgraph representation")
    if other.model.num_leads != ref.model.num_leads:
        raise ValueError("all --ckpt seeds must share one lead count")
    if not np.array_equal(other.dataset.exam_indices, ref.dataset.exam_indices):
        raise ValueError("all --ckpt seeds must score the same exams of --dataset")


def _open_seeds(
    args: argparse.Namespace, device: torch.device, stack: ExitStack
) -> tuple[CheckpointDatasetBundle, list[SeedModel]]:
    exam_ids = args.exam_ids.read_text().split() if args.exam_ids is not None else None
    bundles = [
        stack.enter_context(load_checkpoint_and_dataset(c, args.dataset, device, exam_ids=exam_ids))
        for c in args.ckpt
    ]
    ref = bundles[0]
    for other in bundles[1:]:
        _check_same_contract(ref, other)
    seeds = [
        SeedModel(
            index=i,
            ckpt=ckpt,
            model=b.model,
            thresholds=_thresholds(b.state, b.model.num_classes, args.threshold_mode),
        )
        for i, (ckpt, b) in enumerate(zip(args.ckpt, bundles, strict=True))
    ]
    if args.ig_baseline_dataset is not None:
        _attach_feature_medians(args, ref, bundles, seeds)
    return ref, seeds


def _check_baseline_source(args: argparse.Namespace) -> None:
    """Refuse a feature-median baseline drawn from the evaluated file itself."""
    if args.ig_baseline_dataset is None:
        return
    if args.ig_baseline_dataset.resolve() == args.dataset.resolve():
        raise ValueError(
            "--ig-baseline-dataset must be a training HDF5, not the evaluated --dataset "
            "(a baseline estimated on the evaluated exams leaks them)"
        )


def _sorted_digest(exam_ids: np.ndarray) -> str:
    return exam_ids_sha256(np.asarray(exam_ids)[exam_id_order(exam_ids)])


def _dataset_source_name(path: Path) -> str:
    with h5py.File(path, "r") as h5:
        raw = h5.attrs.get("dataset_source", "")
        if not raw and "config_json" in h5.attrs:
            cfg = json.loads(
                h5.attrs["config_json"].decode("utf-8")
                if isinstance(h5.attrs["config_json"], bytes)
                else str(h5.attrs["config_json"])
            )
            raw = cfg.get("dataset_source", "")
    return raw.decode("utf-8") if isinstance(raw, bytes) else str(raw)


def _baseline_positions(state: dict[str, Any], exam_ids: np.ndarray) -> np.ndarray:
    """Require a verified checkpoint training split and return only its ``PART_TRAIN`` rows."""
    record = resolve_split_record(state)
    order = exam_id_order(exam_ids)
    if record is None or record.sorted_exam_ids_sha256 != exam_ids_sha256(exam_ids[order]):
        raise ValueError(
            "--ig-baseline-dataset does not match the checkpoint's training split provenance; "
            "refusing to estimate IG baselines from an unverified file"
        )
    part = np.empty_like(record.part)
    part[order] = record.part
    return np.flatnonzero(part == PART_TRAIN).astype(np.int64)


def _attach_feature_medians(
    args: argparse.Namespace,
    ref: CheckpointDatasetBundle,
    bundles: Sequence[CheckpointDatasetBundle],
    seeds: Sequence[SeedModel],
) -> None:
    path = args.ig_baseline_dataset
    baseline_source = _dataset_source_name(path).lower()
    if baseline_source in HELD_OUT_SOURCES:
        raise ValueError(
            f"--ig-baseline-dataset has held-out dataset_source={baseline_source!r}; "
            "refusing to estimate IG baselines on a held-out evaluation dataset"
        )
    eval_source = _dataset_source_name(args.dataset).lower()
    eval_ids = {str(eid) for eid in ref.meta.exam_ids}
    eval_digest = _sorted_digest(ref.meta.exam_ids)
    cache: dict[bytes, torch.Tensor] = {}
    for seed, bundle in zip(seeds, bundles, strict=True):
        meta = require_compatible_dataset(bundle.state, path)
        if _sorted_digest(meta.exam_ids) == eval_digest:
            raise ValueError("--ig-baseline-dataset holds exactly the exams of --dataset")
        positions = _baseline_positions(bundle.state, np.asarray(meta.exam_ids))
        if positions.size == 0:
            raise ValueError(f"{path} has no training exams for {seed.ckpt}")
        if baseline_source == eval_source:
            train_ids = {str(meta.exam_ids[int(i)]) for i in positions}
            overlap = train_ids & eval_ids
            if overlap:
                raise ValueError(
                    f"--ig-baseline-dataset shares {len(overlap)} exam(s) with --dataset"
                )
        key = positions.tobytes()
        if key not in cache:
            ds = ExamGraphDataset(
                path,
                positions,
                num_leads=bundle.model.num_leads,
                subgraph_representation=resolve_subgraph_representation(bundle.state),
            )
            try:
                cache[key] = estimate_feature_medians(ds, seed=args.seed)
            finally:
                ds.close()
        seed.feature_medians = cache[key]
        seed.feature_medians_train_part_only = True


@dataclass(frozen=True)
class Edit:
    """A counterfactual exam ready for the model, or why it could not be built."""

    kwargs: dict[str, Any] | None
    feasible: bool
    unchanged_fraction: float | None
    achieved_bpm: float | None = None
    achieved_rr_cv: float | None = None
    error: str | None = None


def _build_edit(make: Callable[[], ExamTimeline | EditResult], device: torch.device) -> Edit:
    try:
        out = make()
    except ValueError as exc:
        return Edit(None, False, None, error=str(exc))
    if isinstance(out, EditResult):
        return Edit(
            _forward_kwargs(out.timeline, device),
            out.feasible,
            out.unchanged_fraction,
            achieved_bpm=out.achieved_bpm,
            achieved_rr_cv=out.achieved_rr_cv,
        )
    return Edit(
        _forward_kwargs(out, device),
        True,
        None,
        achieved_bpm=measured_heart_rate_bpm(out),
        achieved_rr_cv=measured_rr_cv(out),
    )


def _delineate(
    h5: h5py.File, exam_idx: int, timeline: ExamTimeline, exam_id: str
) -> tuple[ExamDelineation | None, dict[str, Any]]:
    try:
        sig = load_preprocessed_exam_signal(h5, exam_idx)
        d = delineate_exam(sig.signal, sig.sampling_rate, timeline, exam_id=exam_id)
    except (ValueError, IndexError, KeyError, OSError) as exc:
        return None, {"error": f"{type(exc).__name__}: {exc}"}
    return d, {
        "n_beats": len(d.beats),
        "complete_fraction": d.complete_fraction,
        "region_availability_fractions": d.region_availability_fractions,
        "delineator_error_beats": d.delineator_error_beats,
    }


class ExamContext:
    """Model-independent state of one exam: built once, shared by every seed."""

    def __init__(
        self,
        *,
        args: argparse.Namespace,
        bundle: CheckpointDatasetBundle,
        source: TimelineSource,
        h5: h5py.File,
        pos: int,
        device: torch.device,
    ) -> None:
        self.args = args
        self.device = device
        self.exam_idx = int(bundle.dataset.exam_indices[pos])
        self.exam_id = str(bundle.meta.exam_ids[self.exam_idx])
        self.gt = np.flatnonzero(bundle.dataset.labels[pos] > 0).tolist()
        self.inputs = single_exam_inputs(bundle.dataset, pos, device)
        self.timeline = source.exam(self.exam_idx)
        self.timeline_kwargs = _forward_kwargs(self.timeline, device)
        self.fixed_masks = fixed_region_masks(self.inputs["node_rpeak_t"])
        delineation: ExamDelineation | None = None
        self.delineation_info: dict[str, Any] = {"mode": args.delineation}
        if args.delineation != "fixed":
            delineation, info = _delineate(h5, self.exam_idx, self.timeline, self.exam_id)
            self.delineation_info.update(info)
        self.landmarks = (
            landmarks_array(
                delineation,
                self.timeline,
                rule="beat_complete" if args.availability == "beat_complete" else "per_region",
            )
            if delineation is not None
            else None
        )
        self.mask_sets = self._mask_sets(delineation)
        self.meta = bundle.meta
        self._prepared_deletions: dict[str, tuple[PreparedCoalitionState, ...] | None] = {}
        self._empty_mask_regions: dict[str, list[str]] = {}

    def prepared_deletions(self, variant: str) -> tuple[PreparedCoalitionState, ...] | None:
        if variant not in self._prepared_deletions:
            masks = self.mask_sets[variant]
            empty = [
                r
                for r, m in (("pr", masks.pr), ("qrs", masks.qrs), ("t", masks.t))
                if not bool(m.any())
            ]
            self._empty_mask_regions[variant] = empty
            if empty:
                self._prepared_deletions[variant] = None
            else:
                self._prepared_deletions[variant] = prepare_eight_state_deletions(
                    self.inputs,
                    masks,
                    representation=self.timeline.representation,
                    exact_coords=self.exact_coords,
                    edge_attr_names=self.meta.edge_attr_names,
                    node_feature_names=self.meta.node_feature_names,
                )
        return self._prepared_deletions[variant]

    def _mask_sets(self, delineation: ExamDelineation | None) -> dict[str, RegionNodeMasks]:
        mode = self.args.delineation
        sets: dict[str, RegionNodeMasks] = {}
        if mode in ("fixed", "both"):
            sets["fixed"] = self.fixed_masks
        if delineation is not None:
            for rule in _rules(self.args.availability):
                sets[f"prominence:{rule}"] = delineated_region_masks(
                    delineation, self.timeline, rule=rule, device=self.device
                )
                if mode == "both":
                    sets[f"fixed_common:{rule}"] = fixed_common_support_masks(
                        delineation, self.timeline, self.inputs["node_rpeak_t"], rule=rule
                    )
        n_nodes = int(self.inputs["x"].shape[0])
        for name, masks in sets.items():
            if masks.pr.shape != (n_nodes,):
                raise ValueError(f"exam {self.exam_id}: {name} masks do not align with its nodes")
        return sets

    @cached_property
    def exact_coords(self) -> tuple[np.ndarray, np.ndarray] | None:
        return exact_node_coords(self.timeline)

    @cached_property
    def node_vars(self) -> NodeVariables:
        return node_variables(self.timeline).to(self.device)

    @cached_property
    def time_baseline(self) -> torch.Tensor:
        if self.args.time_baseline == "median":
            return beat_median_times(self.node_vars)
        return contracted_beat_times(self.node_vars, scale=0.1)

    @cached_property
    def equalize_rr_edit(self) -> Edit:
        return _build_edit(partial(equalize_rr, self.timeline), self.device)

    @cached_property
    def rhythm_edits(self) -> dict[str, Edit]:
        tl = self.timeline
        rng = np.random.default_rng([self.args.seed, self.exam_idx])
        makers: dict[str, Callable[[], ExamTimeline | EditResult]] = {
            "shuffled": partial(shuffled_beats, tl, rng),
            "template": partial(template_beats, tl),
            "template_rr": partial(template_beats, tl, keep_rr=True),
        }
        for bpm in self.args.rate_bpms:
            makers[_rate_key("uniform_rate", bpm)] = partial(uniform_rate, tl, bpm)
            if self.landmarks is not None:
                makers[_rate_key("interval_preserving_rate", bpm)] = partial(
                    interval_preserving_rate, tl, self.landmarks, bpm
                )
        edits = {name: _build_edit(make, self.device) for name, make in makers.items()}
        return {"equalize_rr": self.equalize_rr_edit, **edits}

    @cached_property
    def segment_edits(self) -> dict[str, dict[str, Edit]]:
        variants: dict[str, np.ndarray | None] = {}
        if self.args.delineation in ("fixed", "both") or self.landmarks is None:
            variants["fixed"] = None
        if self.landmarks is not None:
            variants["prominence"] = self.landmarks
        return {
            variant: {
                f"{seg}_x{factor:g}": _build_edit(
                    partial(scale_segment_fixed_hr, self.timeline, seg, factor, landmarks=marks),
                    self.device,
                )
                for seg in SEGMENTS
                for factor in self.args.segment_factors
            }
            for variant, marks in variants.items()
        }


class SeedExam:
    """One seed's view of one exam, caching what several analyses share."""

    def __init__(self, ctx: ExamContext, seed: SeedModel, class_names: list[str], meta: Any):
        self.ctx = ctx
        self.seed = seed
        self.model = seed.model
        self.class_names = class_names
        self.meta = meta
        self.base = _logits(self.model, ctx.inputs)
        self.called = seed.called(self.base)
        self.targets = ctx.gt if ctx.gt else [int(np.argmax(self.base))]

    def called_map(self, logits: np.ndarray) -> dict[str, bool]:
        return {n: bool(v) for n, v in zip(self.class_names, self.seed.called(logits), strict=True)}

    def score_edit(self, edit: Edit) -> dict[str, Any]:
        if edit.kwargs is None:
            return {
                "feasible": False,
                "unchanged_fraction": None,
                "achieved_bpm": edit.achieved_bpm,
                "achieved_rr_cv": edit.achieved_rr_cv,
                "error": edit.error,
            }
        logits = _logits(self.model, edit.kwargs)
        return {
            "feasible": edit.feasible,
            "unchanged_fraction": edit.unchanged_fraction,
            "achieved_bpm": edit.achieved_bpm,
            "achieved_rr_cv": edit.achieved_rr_cv,
            "logit_delta": {
                n: float(logits[c] - self.base[c]) for c, n in enumerate(self.class_names)
            },
            "called": self.called_map(logits),
        }

    @cached_property
    def attention(self) -> AttentionSummary:
        return extract_attention_summary(self.model, self.ctx.inputs)

    @cached_property
    def lead_game_inputs(self) -> tuple[torch.Tensor, torch.Tensor]:
        tokens, present, _ = lead_tokens(self.model, self.ctx.inputs)
        return tokens[0], present[0]

    @cached_property
    def lead_coalition_values(self) -> torch.Tensor:
        _, values = coalition_table(self.model, *self.lead_game_inputs)
        return values

    @cached_property
    def lead_shapley(self) -> dict[str, Any]:
        return exact_lead_shapley(
            self.model, *self.lead_game_inputs, values=self.lead_coalition_values
        )

    @cached_property
    def morph_roles(self) -> dict[int, Role]:
        names = self.class_names
        roles: dict[int, Role] = {
            c: "positive" for c in self.ctx.gt if names[c] in MORPHOLOGY_CLASSES
        }
        if self.ctx.args.include_negatives:
            for c, name in enumerate(names):
                if name in MORPHOLOGY_CLASSES and c not in self.ctx.gt:
                    roles[c] = "negative"
        return roles or {self.targets[0]: "fallback"}

    @cached_property
    def region_games(self) -> dict[str, dict[str, dict[str, Any]]]:
        return {variant: self._region_game(variant) for variant in self.ctx.mask_sets}

    def _region_game(self, variant: str) -> dict[str, dict[str, Any]]:
        prepared = self.ctx.prepared_deletions(variant)
        if prepared is None:
            empty = self.ctx._empty_mask_regions.get(variant, [])
            return {
                self.class_names[c]: {
                    "role": role,
                    "called": bool(self.called[c]),
                    "error": "empty_region_mask",
                    "empty_regions": empty,
                }
                for c, role in self.morph_roles.items()
            }
        coal = score_eight_state_deletions(
            self.model,
            prepared,
            target_classes=tuple(self.morph_roles),
        )
        return {
            self.class_names[c]: {
                "role": role,
                "called": bool(self.called[c]),
                **_shapley_entry(coal[c]),
            }
            for c, role in self.morph_roles.items()
        }


def _shapley_entry(ev: CoalitionEvaluation) -> dict[str, Any]:
    states = {
        s.state: {
            "logit": None if s.score is None else s.score.logit,
            "removed_nodes": s.removed_nodes,
            "removed_subgraphs": s.removed_subgraphs,
            "empty_window_fractions": s.empty_window_fractions,
            "failure": s.failure,
        }
        for s in ev.states
    }
    try:
        values = ev.score_values("logit")
        sh = exact_regional_shapley(values)
        fe = factorial_effects(values)
    except (ValueError, ArithmeticError) as exc:
        return {"error": str(exc), "states": states}
    return {
        "contributions_logit": sh.contributions,
        "joint_drop_logit": sh.joint_drop,
        "efficiency_error": sh.efficiency_error,
        "pair_interactions_logit": sh.pair_interactions,
        "factorial_grand_mean": fe.grand_mean,
        "factorial_effects": fe.effects,
        "states": states,
    }


def _attention(se: SeedExam) -> dict[str, Any]:
    attn = se.attention
    masks = se.ctx.mask_sets
    lw = attn.inter_lead_per_class.cpu().numpy()
    lp = attn.lead_present.cpu().numpy().astype(bool)
    out: dict[str, Any] = {
        "intra_beat_region_lift": {
            v: _region_lifts(attn.intra_beat_node_attention, m) for v, m in masks.items()
        },
        "top_leads_by_class": {
            se.class_names[c]: _top_leads(lw[c], "weight", present=lp) for c in se.targets
        },
    }
    if attn.regional_gate is not None:
        out["regional_gate_region_lift"] = {
            v: _region_lifts(attn.regional_gate, m) for v, m in masks.items()
        }
    if attn.lead_self_attn is not None:
        incoming = np.full(lp.shape, np.nan)
        incoming[lp] = attn.lead_self_attn.cpu().numpy()[lp][:, lp].mean(axis=0)
        out["lead_self_attention_incoming"] = _top_leads(
            incoming, "weight", k=int(lp.sum()), present=lp
        )
    return out


def _ig_entry(
    se: SeedExam, c: int, baseline: torch.Tensor | None, steps: int
) -> tuple[dict[str, Any], float]:
    inputs = se.ctx.inputs
    recompute_edges = se.ctx.timeline.representation.edge_attributes == "derived"
    res = node_ig(
        se.model,
        inputs,
        target_class=c,
        steps=steps,
        micro_batch=8,
        baseline=baseline,
        recompute_derived_edges=recompute_edges,
    )
    win = region_window(se.class_names[c])
    exp_lift = (
        region_alignment(res.node_importance, region_node_mask(inputs["node_rpeak_t"], win)).lift
        if win is not None
        else None
    )
    entry = {
        "prediction_gap": res.prediction_gap,
        "completeness_gap": res.completeness_gap,
        "expected_region_lift": exp_lift,
        "region_lift": {
            v: _region_lifts(res.node_importance, m) for v, m in se.ctx.mask_sets.items()
        },
    }
    return entry, res.completeness_gap


def _ig(se: SeedExam) -> dict[str, Any]:
    steps = se.ctx.args.ig_steps
    medians = se.seed.feature_medians
    out: dict[str, Any] = {}
    for c in se.targets:
        entry, _ = _ig_entry(se, c, None, steps)
        if medians is not None:
            x = se.ctx.inputs["x"]
            base = medians.to(device=x.device, dtype=x.dtype).expand_as(x).clone()
            entry["feature_median"], _ = _ig_entry(se, c, base, steps)
        out[se.class_names[c]] = entry
    return out


def _node_time(se: SeedExam) -> dict[str, Any]:
    ctx = se.ctx
    nv, steps = ctx.node_vars, ctx.args.ig_steps
    out: dict[str, Any] = {}
    for c in se.targets:
        ta = time_amp_ig(
            se.model,
            nv,
            ctx.time_baseline,
            torch.zeros_like(nv.amp),
            target_class=c,
            steps=steps,
            micro_batch=8,
            rtol=1e-2,
            max_gradients=max(steps * 8, 256),
        )
        t_abs, a_abs = float(ta.time.abs().sum()), float(ta.amp.abs().sum())
        t_sum, a_sum = float(ta.time.sum()), float(ta.amp.sum())
        gap = ta.f_input - ta.f_baseline
        tot = max(t_abs + a_abs, 1e-12)
        out[se.class_names[c]] = {
            "time_baseline": ctx.args.time_baseline,
            "time_share": t_abs / tot,
            "amp_share": a_abs / tot,
            "time_sum": t_sum,
            "amp_sum": a_sum,
            "logit_gap": gap,
            "completeness_gap": abs((t_sum + a_sum) - gap),
            "quadrature_miss": ta.quadrature_miss,
            "gradients": ta.gradients,
            "regional": {v: regional_time_amp_summary(ta, m) for v, m in ctx.mask_sets.items()},
        }
    return out


def _region_shapley(se: SeedExam) -> dict[str, Any]:
    return se.region_games


def _rhythm(se: SeedExam) -> dict[str, Any]:
    return {name: se.score_edit(edit) for name, edit in se.ctx.rhythm_edits.items()}


def _segment_sweep(se: SeedExam) -> dict[str, Any]:
    return {
        variant: {name: se.score_edit(edit) for name, edit in edits.items()}
        for variant, edits in se.ctx.segment_edits.items()
    }


def _per_lead(matrix: np.ndarray, players: Sequence[int], class_names: Sequence[str]) -> dict:
    return {
        name: {TWELVE_LEAD_DISPLAY_NAMES[p]: float(matrix[p, c]) for p in players}
        for c, name in enumerate(class_names)
    }


def _lead_shapley(se: SeedExam) -> dict[str, Any]:
    ls = se.lead_shapley
    _, present = se.lead_game_inputs
    masks = sample_coalition_masks(present, seed=se.ctx.args.seed)
    gap = check_lead_factorization(se.model, se.ctx.inputs, masks)
    players = ls["present_leads"]
    sh = np.asarray(ls["shapley_logit"], dtype=np.float64)
    alone = np.asarray(ls["lead_alone_logits"], dtype=np.float64)
    loo = np.asarray(ls["leave_one_out_logits"], dtype=np.float64)
    names = se.class_names
    return {
        "present_leads": [TWELVE_LEAD_DISPLAY_NAMES[p] for p in players],
        "efficiency_error": ls["efficiency_error"],
        "factorization_gap": gap,
        "n_factorization_coalitions": int(masks.shape[0]),
        "full_logits": dict(zip(names, ls["full_logits"], strict=True)),
        "empty_logits": dict(zip(names, ls["empty_logits"], strict=True)),
        "shapley_logit": _per_lead(sh, players, names),
        "lead_alone_logits": _per_lead(alone, players, names),
        "leave_one_out_logits": _per_lead(loo, players, names),
        "top_leads_by_class": {names[c]: _top_leads(sh[:, c], "shapley_logit") for c in se.targets},
        "single_lead_sufficient": {
            names[c]: bool((_sigmoid(alone[players, c]) >= se.seed.thresholds[c]).any())
            for c in se.targets
        },
    }


def _lead_interactions(se: SeedExam) -> dict[str, Any]:
    tokens, present = se.lead_game_inputs
    values = se.lead_coalition_values
    out: dict[str, Any] = {"class_names": se.class_names}
    for key, territories in LEAD_TERRITORIES.items():
        try:
            out[key] = lead_interactions(
                se.model,
                tokens,
                present,
                territories,
                values=values,
                include_pairs=(key == "canonical"),
            )
        except ValueError as exc:
            out[key] = {"error": str(exc)}
    return out


def _lead_faithfulness(se: SeedExam) -> tuple[dict[str, Any], dict[str, Any]]:
    tokens, present = se.lead_game_inputs
    values = se.lead_coalition_values
    attn = se.attention.inter_lead_per_class
    sh = torch.tensor(se.lead_shapley["shapley_logit"], dtype=torch.float64)
    lead_self: torch.Tensor | None = None
    if se.attention.lead_self_attn is not None:
        lp = se.attention.lead_present.bool()
        mat = se.attention.lead_self_attn.float()
        incoming = torch.zeros(lp.shape, dtype=torch.float64, device=mat.device)
        if bool(lp.any()):
            incoming[lp] = mat[lp][:, lp].double().mean(dim=0)
        lead_self = incoming
    cq_out: dict[str, Any] = {}
    lt_out: dict[str, Any] = {}
    for c in se.targets:
        try:
            res = evaluate_lead_faithfulness(
                se.model,
                tokens,
                present,
                attn[c],
                sh[:, c],
                target_class=c,
                seed=se.ctx.args.seed,
                coalition_values=values,
            )
            cq_out[se.class_names[c]] = asdict(res)
        except ValueError as exc:
            cq_out[se.class_names[c]] = {"error": str(exc)}
        if lead_self is not None:
            try:
                res_lt = evaluate_lead_faithfulness(
                    se.model,
                    tokens,
                    present,
                    lead_self,
                    sh[:, c],
                    target_class=c,
                    seed=se.ctx.args.seed,
                    coalition_values=values,
                )
                lt_out[se.class_names[c]] = asdict(res_lt)
            except ValueError as exc:
                lt_out[se.class_names[c]] = {"error": str(exc)}
    return cq_out, lt_out


def _regional_faithfulness(se: SeedExam) -> dict[str, Any]:
    attn = se.attention
    scorers = {"intra_beat": attn.intra_beat_node_attention}
    if attn.regional_gate is not None:
        scorers["regional_gate"] = attn.regional_gate
    out: dict[str, Any] = {}
    for variant, games in se.region_games.items():
        masks = se.ctx.mask_sets[variant]
        for cname, entry in games.items():
            if "contributions_logit" not in entry:
                continue
            direction: Literal["positive", "rule_out"] = (
                "rule_out" if entry["role"] == "negative" else "positive"
            )
            for scorer, scores in scorers.items():
                try:
                    res = asdict(
                        evaluate_regional_faithfulness(
                            scores, masks, entry["contributions_logit"], direction=direction
                        )
                    )
                except ValueError as exc:
                    res = {"error": str(exc)}
                out.setdefault(variant, {}).setdefault(cname, {})[scorer] = {
                    **res,
                    "role": entry["role"],
                }
    return out


def _faithfulness(se: SeedExam) -> dict[str, Any]:
    cq, lt = _lead_faithfulness(se)
    out: dict[str, Any] = {"lead": cq, "regional": _regional_faithfulness(se)}
    if lt:
        out["lead_transformer"] = lt
    return out


def _pathways(se: SeedExam) -> dict[str, Any]:
    abl = evaluate_pathway_ablations(se.model, se.ctx.inputs, se.class_names)

    def first(group: Mapping[str, Mapping[str, list[float]]]) -> dict[str, dict[str, float]]:
        return {k: {n: float(v[0]) for n, v in per.items()} for k, per in group.items()}

    out: dict[str, Any] = {
        "readout_branches": first(abl["readout_branches"]),
        "pathways": first(abl["pathways"]),
    }
    eq = se.ctx.equalize_rr_edit
    swaps: dict[str, Any] = {}
    for swap in RHYTHM_SWAPS:
        if eq.kwargs is None:
            swaps[swap] = {"error": f"equalize_rr: {eq.error}"}
            continue
        try:
            logits = swap_rhythm_pathways(se.model, se.ctx.inputs, eq.kwargs, swap=swap)
        except ValueError as exc:
            swaps[swap] = {"error": str(exc)}
            continue
        row = logits[0].double().cpu().numpy()
        swaps[swap] = {n: float(row[c] - se.base[c]) for c, n in enumerate(se.class_names)}
    out["rhythm_swaps"] = swaps
    return out


ANALYSIS_FNS: dict[str, Callable[[SeedExam], dict[str, Any]]] = {
    "attention": _attention,
    "ig": _ig,
    "node_time": _node_time,
    "region_shapley": _region_shapley,
    "rhythm": _rhythm,
    "segment_sweep": _segment_sweep,
    "lead_shapley": _lead_shapley,
    "lead_interactions": _lead_interactions,
    "faithfulness": _faithfulness,
    "pathways": _pathways,
}


def _exam_seed_record(se: SeedExam, analyses: Sequence[str]) -> dict[str, Any]:
    ctx = se.ctx
    tl_logits = _logits(se.model, ctx.timeline_kwargs)
    fm = ctx.fixed_masks
    rec: dict[str, Any] = {
        "exam_id": ctx.exam_id,
        "exam_idx": ctx.exam_idx,
        "seed_index": se.seed.index,
        "ckpt": str(se.seed.ckpt),
        "positive_classes": [se.class_names[c] for c in ctx.gt],
        "logits": dict(zip(se.class_names, se.base.tolist(), strict=True)),
        "called": se.called_map(se.base),
        "timeline_logit_parity": float(np.abs(se.base - tl_logits).max()),
        "measured_bpm": measured_heart_rate_bpm(ctx.timeline),
        "measured_rr_cv": measured_rr_cv(ctx.timeline),
        "unassigned_region_node_fraction": float((~(fm.pr | fm.qrs | fm.t)).float().mean()),
        "delineation": ctx.delineation_info,
        "mask_variants": list(ctx.mask_sets),
    }
    for name in analyses:
        rec[name] = ANALYSIS_FNS[name](se)
    return rec


def _has_label(rec: dict[str, Any], cname: str, positive: bool = True) -> bool:
    return (cname in rec["positive_classes"]) == positive


def _edit_call(rec: dict[str, Any], edit: str, cname: str) -> float | None:
    r = rec["rhythm"].get(edit)
    if r is None or not r.get("feasible") or "called" not in r:
        return None
    return float(r["called"][cname])


def _retained(rec: dict[str, Any], edit: str, cname: str) -> float | None:
    return _edit_call(rec, edit, cname) if rec["called"][cname] else None


def _sufficient(rec: dict[str, Any], cname: str) -> float | None:
    suff = rec["lead_shapley"]["single_lead_sufficient"]
    return float(suff[cname]) if rec["called"][cname] and cname in suff else None


def _mean_metric(entries: Mapping[str, Any], metric: str) -> float | None:
    values = [
        float(e[metric])
        for e in entries.values()
        if isinstance(e, Mapping) and e.get(metric) is not None
    ]
    return _mean_finite(values)


def _lead_faith(rec: dict[str, Any], metric: str, key: str = "lead") -> float | None:
    return _mean_metric(rec["faithfulness"].get(key, {}), metric)


def _regional_faith_role(
    rec: dict[str, Any],
    variant: str,
    cname: str,
    scorer_entry: Any,
    *,
    include_negatives: bool,
) -> str:
    if isinstance(scorer_entry, dict) and scorer_entry.get("role") is not None:
        return str(scorer_entry["role"])
    region_entry = rec.get("region_shapley", {}).get(variant, {}).get(cname, {})
    if isinstance(region_entry, dict) and region_entry.get("role") is not None:
        return str(region_entry["role"])
    # Legacy JSONL records from --analyses faithfulness without region_shapley:
    # reconstruct the exact role produced by SeedExam.morph_roles.
    if "positive_classes" not in rec:
        raise ValueError(
            f"record for exam_id={rec.get('exam_id')!r} cannot determine regional faithfulness "
            f"role for {variant}/{cname}: missing 'role', 'region_shapley', and 'positive_classes'"
        )
    if cname in MORPHOLOGY_CLASSES:
        if cname in rec["positive_classes"]:
            return "positive"
        return "negative" if include_negatives else "fallback"
    return "fallback"


def _regional_faith(
    rec: dict[str, Any],
    variant: str,
    scorer: str,
    metric: str,
    role: str,
    *,
    include_negatives: bool,
) -> float | None:
    per_class = rec["faithfulness"]["regional"].get(variant, {})
    filtered = {
        c: entry
        for c, scorers in per_class.items()
        if isinstance((entry := scorers.get(scorer)), dict)
        and _regional_faith_role(rec, variant, c, entry, include_negatives=include_negatives)
        == role
    }
    return _mean_metric(filtered, metric)


def _pathway_delta(rec: dict[str, Any], group: str, name: str, cname: str) -> float | None:
    return rec["pathways"][group].get(name, {}).get(cname)


def _rate_curve(calls: np.ndarray) -> list[float | None]:
    finite = np.isfinite(calls)
    num = np.where(finite, calls, 0.0).sum(axis=(0, 1))
    den = finite.sum(axis=(0, 1))
    return [float(n / d) if d else None for n, d in zip(num, den, strict=True)]


class _Aggregator:
    """Lay per-record cells out as ``[E, S]`` and summarise them with exam bootstraps."""

    def __init__(self, records: Sequence[dict[str, Any]], args: argparse.Namespace) -> None:
        self.records = records
        self.args = args
        self.grid: dict[str, dict[int, dict[str, Any]]] = {}
        for rec in records:
            self.grid.setdefault(rec["exam_id"], {})[rec["seed_index"]] = rec
        self.n_seeds = 1 + max(rec["seed_index"] for rec in records)
        self.class_names = list(records[0]["logits"])
        seen = {c for rec in records for c in rec["positive_classes"]}
        self.positive_classes = [c for c in self.class_names if c in seen]

    def matrix(
        self,
        cell: Callable[..., float | None],
        *,
        keep: Callable[[dict[str, Any]], bool] | None = None,
        **kw: Any,
    ) -> np.ndarray:
        rows = []
        for per_seed in self.grid.values():
            if keep is not None and not keep(next(iter(per_seed.values()))):
                continue
            row = np.full(self.n_seeds, np.nan)
            for s, rec in per_seed.items():
                value = cell(rec, **kw)
                row[s] = np.nan if value is None else float(value)
            rows.append(row)
        return np.asarray(rows, dtype=np.float64).reshape(-1, self.n_seeds)

    def ci(
        self,
        cell: Callable[..., float | None],
        *,
        keep: Callable[[dict[str, Any]], bool] | None = None,
        **kw: Any,
    ) -> dict[str, Any] | None:
        mat = self.matrix(cell, keep=keep, **kw)
        if mat.size == 0:
            return None
        n, seed = self.args.bootstrap_resamples, self.args.seed
        return asdict(exam_bootstrap_ci(mat, n_resamples=n, seed=seed))

    def regional(self) -> dict[str, Any]:
        groups: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
        empty_by_region: dict[tuple[str, str, str], dict[str, int]] = defaultdict(
            lambda: dict.fromkeys(SEGMENTS, 0)
        )
        for rec in self.records:
            for variant, games in rec["region_shapley"].items():
                for cname, entry in games.items():
                    role = entry["role"]
                    if role == "fallback" or cname not in EXPECTED_REGION:
                        continue
                    key = (variant, cname, role)
                    correct = bool(entry["called"]) == (role == "positive")
                    empty = list(entry.get("empty_regions", ()))
                    if not empty and "states" in entry:
                        empty = [
                            r
                            for r in SEGMENTS
                            if entry["states"].get(r, {}).get("removed_nodes") == 0
                        ]
                    for r in empty:
                        if r in empty_by_region[key]:
                            empty_by_region[key][r] += 1
                    contribs = None if empty else entry.get("contributions_logit")
                    groups[key].append(
                        {
                            "exam_id": rec["exam_id"],
                            "seed": rec["seed_index"],
                            "correct": correct,
                            "contributions": contribs,
                        }
                    )
        out: dict[str, Any] = {}
        for key in sorted(groups):
            variant, cname, role = key
            direction: Literal["positive", "rule_out"] = (
                "rule_out" if role == "negative" else "positive"
            )
            summary = regional_verdict_summary(
                groups[key],
                expected_region=EXPECTED_REGION[cname].value,
                direction=direction,
                expected_n_seeds=self.n_seeds,
            )
            summary["empty_region_counts"] = empty_by_region[key]
            out.setdefault(variant, {}).setdefault(cname, {})[role] = summary
        return out

    def _crossing(self, cname: str, kind: str, keep: Callable[[dict[str, Any]], bool]) -> dict:
        bpms, direction = self.args.rate_bpms, RATE_DIRECTIONS[cname]
        calls = np.stack(
            [
                self.matrix(_edit_call, keep=keep, edit=_rate_key(kind, b), cname=cname)
                for b in bpms
            ],
            axis=-1,
        )
        window = RATE_CROSSING_WINDOWS.get(cname)
        bpms_arr = np.asarray(bpms, dtype=np.float64)
        in_win = (
            (bpms_arr >= window[0]) & (bpms_arr <= window[1])
            if window is not None
            else np.ones(len(bpms), dtype=bool)
        )
        # Match crossing_bpm's complete-case cohort (requires >= 2 BPMs inside window);
        # out-of-window points in `curve` average over feasible cells of that same cohort.
        complete = (
            np.isfinite(calls[:, :, in_win]).all(axis=2)
            if calls.shape[0] and int(in_win.sum()) >= 2
            else np.zeros(calls.shape[:2], dtype=bool)
        )
        entry: dict[str, Any] = {
            "direction": direction,
            "bpms": list(bpms),
            "window": None if window is None else list(window),
            "n_exams": int(calls.shape[0]),
            "n_complete_exams": int(complete.any(axis=1).sum()),
            "n_feasible_by_bpm": [
                int(np.isfinite(calls[:, :, i]).any(axis=1).sum()) for i in range(len(bpms))
            ],
            "curve": None,
            "curve_marginal": None,
            "crossing": None,
        }
        if calls.shape[0] and np.isfinite(calls).any():
            entry["curve_marginal"] = _rate_curve(calls)
            if complete.any():
                entry["curve"] = _rate_curve(np.where(complete[:, :, None], calls, np.nan))
            if len(bpms) >= 2:
                res = crossing_bpm(
                    bpms,
                    calls,
                    direction=direction,
                    window=window,
                    n_resamples=self.args.bootstrap_resamples,
                    seed=self.args.seed,
                )
                entry["crossing"] = None if res is None else asdict(res)
        return entry

    def rhythm(self) -> dict[str, Any]:
        retention = {
            c: {
                edit: self.ci(_retained, keep=partial(_has_label, cname=c), edit=edit, cname=c)
                for edit in SEQUENCE_EDITS
            }
            for c in self.positive_classes
        }
        cohorts = ("positive", "negative") if self.args.include_negatives else ("positive",)
        crossings = {
            c: {
                cohort: {
                    kind: self._crossing(
                        c, kind, partial(_has_label, cname=c, positive=cohort == "positive")
                    )
                    for kind in RATE_EDITS
                }
                for cohort in cohorts
            }
            for c in RATE_DIRECTIONS
            if c in self.class_names
        }
        return {"sequence_retention": retention, "rate_crossings": crossings}

    def lead_sufficiency(self) -> dict[str, Any]:
        return {
            c: self.ci(_sufficient, keep=partial(_has_label, cname=c), cname=c)
            for c in self.positive_classes
        }

    def faithfulness(self) -> dict[str, Any]:
        lead = {m: self.ci(_lead_faith, metric=m, key="lead") for m in LEAD_FAITHFULNESS_METRICS}
        lead_lt = (
            {
                m: self.ci(_lead_faith, metric=m, key="lead_transformer")
                for m in LEAD_FAITHFULNESS_METRICS
            }
            if any("lead_transformer" in rec["faithfulness"] for rec in self.records)
            else None
        )
        include_negatives = bool(self.args.include_negatives)
        triples = sorted(
            {
                (variant, scorer, role)
                for rec in self.records
                for variant, per_class in rec["faithfulness"]["regional"].items()
                for cname, scorers in per_class.items()
                for scorer, entry in scorers.items()
                if (
                    role := _regional_faith_role(
                        rec, variant, cname, entry, include_negatives=include_negatives
                    )
                )
                in ("positive", "negative")
            }
        )
        regional: dict[str, Any] = {}
        for variant, scorer, role in triples:
            regional.setdefault(variant, {}).setdefault(scorer, {})[role] = {
                m: self.ci(
                    _regional_faith,
                    variant=variant,
                    scorer=scorer,
                    metric=m,
                    role=role,
                    include_negatives=include_negatives,
                )
                for m in REGIONAL_FAITHFULNESS_METRICS
            }
        out: dict[str, Any] = {"lead": lead, "regional": regional}
        if lead_lt is not None:
            out["lead_transformer"] = lead_lt
        return out

    def pathways(self) -> dict[str, Any]:
        first = self.records[0]["pathways"]
        return {
            group: {
                name: {
                    c: self.ci(
                        _pathway_delta,
                        keep=partial(_has_label, cname=c),
                        group=group,
                        name=name,
                        cname=c,
                    )
                    for c in self.positive_classes
                }
                for name in first[group]
            }
            for group in ("readout_branches", "pathways", "rhythm_swaps")
        }


def _aggregate(
    records: Sequence[dict[str, Any]], analyses: Sequence[str], args: argparse.Namespace
) -> dict[str, Any]:
    agg = _Aggregator(records, args)
    out: dict[str, Any] = {
        "n_exams": len(agg.grid),
        "n_seeds": agg.n_seeds,
        "unit": "exam bootstrap",
    }
    sections: dict[str, tuple[str, Callable[[], dict[str, Any]]]] = {
        "region_shapley": ("regional", agg.regional),
        "rhythm": ("rhythm", agg.rhythm),
        "lead_shapley": ("lead_single_lead_sufficiency", agg.lead_sufficiency),
        "faithfulness": ("faithfulness", agg.faithfulness),
        "pathways": ("pathways", agg.pathways),
    }
    for analysis, (key, build) in sections.items():
        if analysis in analyses:
            out[key] = build()
    return out


def _gaps(
    records: Sequence[dict[str, Any]], analysis: str, *, nested: str | None = None
) -> list[float]:
    out: list[float] = []
    for rec in records:
        for entry in rec.get(analysis, {}).values():
            target = entry.get(nested) if nested is not None else entry
            if isinstance(target, dict) and target.get("completeness_gap") is not None:
                out.append(float(target["completeness_gap"]))
    return out


def _compact_for_aggregate(rec: dict[str, Any]) -> dict[str, Any]:
    """Drop heavy per-exam interaction matrices when streaming JSONL so RAM stays small."""
    if "lead_interactions" not in rec:
        return rec
    return {k: v for k, v in rec.items() if k != "lead_interactions"}


def _summary(
    args: argparse.Namespace,
    analyses: Sequence[str],
    seeds: Sequence[SeedModel],
    class_names: Sequence[str],
    records: list[dict[str, Any]],
    *,
    inline_exams: bool = True,
) -> dict[str, Any]:
    lead_gaps = [r["lead_shapley"]["factorization_gap"] for r in records if "lead_shapley" in r]
    first_per_exam = list({r["exam_id"]: r for r in reversed(records)}.values())
    delineation_failures = sum(1 for r in first_per_exam if "error" in r["delineation"])
    delineator_error_beats = sum(
        int(r["delineation"].get("delineator_error_beats", 0)) for r in first_per_exam
    )
    incomplete_delineation_exams = sum(
        1
        for r in first_per_exam
        if "complete_fraction" in r["delineation"] and r["delineation"]["complete_fraction"] == 0.0
    )
    out: dict[str, Any] = {
        "ckpt": str(args.ckpt[0]),
        "ckpts": [str(c) for c in args.ckpt],
        "dataset": str(args.dataset),
        "analyses": list(analyses),
        "n_exams": len({r["exam_id"] for r in records}),
        "n_seeds": len(seeds),
        "n_records": len(records),
        "threshold_mode": args.threshold_mode,
        "thresholds": {
            str(s.ckpt): dict(zip(class_names, s.thresholds.tolist(), strict=True)) for s in seeds
        },
        "delineation": args.delineation,
        "availability": args.availability,
        "n_delineation_failures": delineation_failures,
        "n_delineator_error_beats": delineator_error_beats,
        "n_incomplete_delineation_exams": incomplete_delineation_exams,
        "include_negatives": args.include_negatives,
        "time_baseline": args.time_baseline,
        "ig_baseline_dataset": (
            None if args.ig_baseline_dataset is None else str(args.ig_baseline_dataset)
        ),
        "ig_baseline_train_part_only": (
            None
            if args.ig_baseline_dataset is None
            else all(bool(s.feature_medians_train_part_only) for s in seeds)
        ),
        "rate_bpms": list(args.rate_bpms),
        "segment_factors": list(args.segment_factors),
        "bootstrap_resamples": args.bootstrap_resamples,
        "seed": args.seed,
        "max_timeline_logit_parity": max(r["timeline_logit_parity"] for r in records),
        "max_lead_factorization_gap": max(lead_gaps) if lead_gaps else None,
        "lead_factorization_exams_checked": len(lead_gaps),
        "lead_factorization_coalitions_checked": sum(
            r["lead_shapley"]["n_factorization_coalitions"] for r in records if "lead_shapley" in r
        ),
        "mean_ig_completeness_gap": _mean_finite(_gaps(records, "ig")),
        "mean_ig_feature_median_completeness_gap": _mean_finite(
            _gaps(records, "ig", nested="feature_median")
        ),
        "mean_node_time_completeness_gap": _mean_finite(_gaps(records, "node_time")),
        "records_jsonl": None if args.records_jsonl is None else str(args.records_jsonl),
        "aggregate": _aggregate(records, analyses, args),
    }
    if inline_exams:
        out["exams"] = records
    return out


def _fmt_ci(ci: Mapping[str, Any] | None, fmt: str = "{:.3f}") -> str:
    if ci is None or ci.get("point") is None:
        return "n/a"
    lo, hi = ci.get("lo"), ci.get("hi")
    band = f" [{fmt.format(lo)}, {fmt.format(hi)}]" if lo is not None and hi is not None else ""
    return f"{fmt.format(ci['point'])}{band} (n={ci['n_exams']})"


def _fmt_verdicts(s: Mapping[str, Any]) -> str:
    rate = s["expected_leads_rate"]
    pct = "" if rate is None else f" ({rate:.0%})"
    return (
        f"{s['expected_leads_correct']}/{s['n_correct']}{pct}, "
        f"strict {s['strict_all_seed_exams']}/{s['n_exams']}"
    )


def _print_summary(summary: dict[str, Any]) -> None:
    table = Table(title="LYNX v3 Explainability Summary", header_style="bold cyan")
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
    if summary["mean_ig_completeness_gap"] is not None:
        table.add_row("Mean IG completeness gap", f"{summary['mean_ig_completeness_gap']:.2e}")
    if summary.get("mean_ig_feature_median_completeness_gap") is not None:
        table.add_row(
            "Mean IG median-baseline gap",
            f"{summary['mean_ig_feature_median_completeness_gap']:.2e}",
        )
    if summary["mean_node_time_completeness_gap"] is not None:
        table.add_row(
            "Mean time/amp IG completeness", f"{summary['mean_node_time_completeness_gap']:.2e}"
        )
    agg = summary["aggregate"]
    for variant, per_class in agg.get("regional", {}).items():
        for cname, roles in per_class.items():
            region = next(iter(roles.values()))["expected_region"].upper()
            table.add_row(
                f"{cname} {region} leads ({variant})",
                " | ".join(f"{role} {_fmt_verdicts(s)}" for role, s in roles.items()),
            )
    for cname, cohorts in agg.get("rhythm", {}).get("rate_crossings", {}).items():
        for cohort, kinds in cohorts.items():
            for kind, entry in kinds.items():
                if entry.get("crossing") is not None:
                    table.add_row(
                        f"{cname} {cohort} {kind} crossing (bpm)",
                        _fmt_ci(entry["crossing"], "{:.1f}"),
                    )
    for cname, ci in agg.get("lead_single_lead_sufficiency", {}).items():
        table.add_row(f"{cname} single-lead sufficiency", _fmt_ci(ci))
    lead_faith = agg.get("faithfulness", {}).get("lead", {})
    if lead_faith.get("spearman_rho") is not None:
        table.add_row("Lead attention-Shapley Spearman", _fmt_ci(lead_faith["spearman_rho"]))
    Console().print(table)


def _positions(bundle: CheckpointDatasetBundle, args: argparse.Namespace) -> list[int]:
    labels = bundle.dataset.labels
    pos_list = (
        np.flatnonzero(labels.sum(axis=1) > 0).tolist()
        if args.positives_only
        else list(range(labels.shape[0]))
    )
    sliced = pos_list[args.exam_start : args.exam_end]
    positions = sliced[: args.limit] if args.limit > 0 else sliced
    if not positions:
        raise ValueError("No exams matched the selection criteria")
    return positions


def _run_meta(args: argparse.Namespace, analyses: Sequence[str]) -> dict[str, Any]:
    return {
        "version": 1,
        "ckpts": [str(Path(c).resolve()) for c in args.ckpt],
        "dataset": str(Path(args.dataset).resolve()),
        "analyses": list(analyses),
        "delineation": args.delineation,
        "availability": args.availability,
        "threshold_mode": args.threshold_mode,
        "time_baseline": args.time_baseline,
        "ig_steps": int(args.ig_steps),
        "ig_baseline_dataset": (
            None
            if args.ig_baseline_dataset is None
            else str(Path(args.ig_baseline_dataset).resolve())
        ),
        "include_negatives": bool(args.include_negatives),
        "rate_bpms": [float(b) for b in args.rate_bpms],
        "segment_factors": [float(f) for f in args.segment_factors],
        "seed": int(args.seed),
    }


def _load_existing_jsonl(
    path: Path,
    expected_meta: Mapping[str, Any],
    selected_exam_ids: set[str],
) -> tuple[list[dict[str, Any]], set[tuple[str, int]], bool]:
    """Load and validate existing JSONL records, truncating an incomplete trailing line."""
    records: list[dict[str, Any]] = []
    done: set[tuple[str, int]] = set()
    if not path.exists() or path.stat().st_size == 0:
        return records, done, False
    raw_lines: list[tuple[int, bytes]] = []
    with path.open("rb") as fh:
        while True:
            offset = fh.tell()
            raw = fh.readline()
            if not raw:
                break
            raw_lines.append((offset, raw))
    non_empty = [(off, b) for off, b in raw_lines if b.strip()]
    if not non_empty:
        return records, done, False
    expected_ckpts = list(expected_meta["ckpts"])
    has_header = False
    truncate_to: int | None = None
    for idx, (offset, raw) in enumerate(non_empty):
        is_last = idx == len(non_empty) - 1
        try:
            obj = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            if is_last:
                truncate_to = offset
                break
            raise ValueError(f"{path}: corrupted JSONL line {idx + 1}") from exc
        if idx == 0 and isinstance(obj, dict) and "_meta" in obj:
            has_header = True
            saved = obj["_meta"]
            diffs = [k for k, v in expected_meta.items() if saved.get(k) != v]
            if diffs:
                raise ValueError(
                    f"--resume metadata mismatch on {path} for keys {diffs}; "
                    "use a fresh --records-jsonl or matching run flags"
                )
            continue
        if not isinstance(obj, dict) or "exam_id" not in obj or "seed_index" not in obj:
            if is_last:
                truncate_to = offset
                break
            raise ValueError(f"{path}: malformed record on line {idx + 1}")
        seed_idx = int(obj["seed_index"])
        if not 0 <= seed_idx < len(expected_ckpts):
            raise ValueError(
                f"--resume record seed_index={seed_idx} out of range for {len(expected_ckpts)} ckpts"
            )
        rec_ckpt = obj.get("ckpt")
        if rec_ckpt is None or str(Path(rec_ckpt).resolve()) != expected_ckpts[seed_idx]:
            raise ValueError(
                f"--resume checkpoint mismatch at seed_index={seed_idx}: "
                f"file has {rec_ckpt!r}, current run has {expected_ckpts[seed_idx]!r}"
            )
        eid = str(obj["exam_id"])
        if eid not in selected_exam_ids:
            continue
        key = (eid, seed_idx)
        if key not in done:
            done.add(key)
            records.append(_compact_for_aggregate(obj))
    if truncate_to is not None:
        with path.open("r+b") as fh:
            fh.truncate(truncate_to)
        if truncate_to == 0:
            has_header = False
    return records, done, has_header


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    analyses = tuple(a.strip() for a in args.analyses.split(",") if a.strip())
    if set(analyses) - set(ALL_ANALYSES):
        raise ValueError(f"Unknown analyses {sorted(set(analyses) - set(ALL_ANALYSES))}")
    _check_baseline_source(args)
    device = resolve_device(args.device)
    streaming = args.records_jsonl is not None
    run_meta = _run_meta(args, analyses)

    with ExitStack() as stack:
        ref, seeds = _open_seeds(args, device, stack)
        h5 = stack.enter_context(h5py.File(args.dataset, "r"))
        class_names = list(ref.meta.class_names)
        source = TimelineSource(h5, representation=resolve_subgraph_representation(ref.state))
        positions = _positions(ref, args)
        selected_exam_ids = {
            str(ref.meta.exam_ids[int(ref.dataset.exam_indices[p])]) for p in positions
        }
        records: list[dict[str, Any]] = []
        done: set[tuple[str, int]] = set()
        jsonl_fh = None
        if streaming:
            assert args.records_jsonl is not None
            args.records_jsonl.parent.mkdir(parents=True, exist_ok=True)
            if args.resume:
                records, done, has_header = _load_existing_jsonl(
                    args.records_jsonl, run_meta, selected_exam_ids
                )
                jsonl_fh = stack.enter_context(args.records_jsonl.open("a", encoding="utf-8"))
                if not has_header and args.records_jsonl.stat().st_size == 0:
                    jsonl_fh.write(
                        json.dumps({"_meta": run_meta}, separators=(",", ":"), allow_nan=False)
                        + "\n"
                    )
                    jsonl_fh.flush()
            else:
                jsonl_fh = stack.enter_context(args.records_jsonl.open("w", encoding="utf-8"))
                jsonl_fh.write(
                    json.dumps({"_meta": run_meta}, separators=(",", ":"), allow_nan=False) + "\n"
                )
                jsonl_fh.flush()

        for pos in positions:
            exam_idx = int(ref.dataset.exam_indices[pos])
            exam_id = str(ref.meta.exam_ids[exam_idx])
            pending_seeds = [s for s in seeds if (exam_id, s.index) not in done]
            if not pending_seeds:
                continue
            ctx = ExamContext(args=args, bundle=ref, source=source, h5=h5, pos=pos, device=device)
            for seed in pending_seeds:
                se = SeedExam(ctx, seed, class_names, ref.meta)
                rec = _sanitize_json(_exam_seed_record(se, analyses))
                if jsonl_fh is not None:
                    jsonl_fh.write(json.dumps(rec, separators=(",", ":"), allow_nan=False) + "\n")
                    jsonl_fh.flush()
                    records.append(_compact_for_aggregate(rec))
                else:
                    records.append(rec)

    summary = _sanitize_json(
        _summary(args, analyses, seeds, class_names, records, inline_exams=not streaming)
    )
    _print_summary(summary)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
