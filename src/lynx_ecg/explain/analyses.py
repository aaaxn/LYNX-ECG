"""Every analysis of one exam: what all seeds share, one seed's view of it, and its record."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cached_property, partial
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import torch

from lynx_ecg.data.raw_signal import load_exam_signal
from lynx_ecg.explain import (
    attribution,
    coalition,
    faithfulness,
    lead_game,
    node_time,
    pathways,
    regions,
)
from lynx_ecg.explain import delineation as prominence
from lynx_ecg.explain import timeline as tl
from lynx_ecg.explain.aggregate import rate_key
from lynx_ecg.model.lynx import LynxECGModel
from lynx_ecg.training.checkpoint import Checkpoint
from lynx_ecg.training.dataset import ExamGraphDataset

LEAD_TERRITORIES = {
    "canonical": lead_game.CANONICAL_TERRITORIES,
    "rbbb": lead_game.RBBB_TERRITORIES,
}


@dataclass
class SeedModel:
    """One seed checkpoint with its active decision thresholds."""

    index: int
    ckpt: Path
    checkpoint: Checkpoint
    model: LynxECGModel
    thresholds: np.ndarray
    feature_medians: torch.Tensor | None = None

    def called(self, logits: np.ndarray) -> np.ndarray:
        return _sigmoid(logits) >= self.thresholds


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=np.float64)))


# A scored edit: the fields that describe it, and its model inputs when it could be built.
BuiltEdit = tuple[dict[str, Any], dict[str, Any] | None]


def _build_edit(make: Callable[[], tl.ExamTimeline | tl.Edit], device: torch.device) -> BuiltEdit:
    try:
        made = make()
    except ValueError as exc:
        failed = dict.fromkeys(("unchanged_fraction", "achieved_bpm", "achieved_rr_cv"))
        return {"feasible": False, **failed, "error": str(exc)}, None
    edit = made if isinstance(made, tl.Edit) else tl.Edit(made)
    info = {
        "feasible": edit.feasible,
        "unchanged_fraction": edit.unchanged_fraction,
        "achieved_bpm": tl.measured_heart_rate_bpm(edit.timeline),
        "achieved_rr_cv": tl.measured_rr_cv(edit.timeline),
    }
    return info, tl.exam_inputs(edit.timeline, device)


class ExamContext:
    """Model-independent state of one exam: built once, shared by every seed.

    ``args`` are the parsed options of ``explain_model.py``.
    """

    def __init__(
        self,
        args: argparse.Namespace,
        dataset: ExamGraphDataset,
        h5: h5py.File,
        pos: int,
        device: torch.device,
    ) -> None:
        self.args = args
        self.device = device
        self.class_names = dataset.file.class_names
        self.exam_idx = int(dataset.exams[pos])
        self.exam_id = str(dataset.file.exam_ids[self.exam_idx])
        self.gt = np.flatnonzero(dataset.labels[pos] > 0).tolist()
        self.inputs = dataset.__getitems__([pos]).model_inputs(device)
        self.h5 = h5
        self.timeline = tl.load_timeline(h5, self.exam_idx, dataset.representation)
        self.timeline_inputs = tl.exam_inputs(self.timeline, device)
        self.fixed_masks = regions.region_masks(self.inputs["node_rpeak_t"])

        self.delineation_info: dict[str, Any] = {"mode": args.delineation}
        delineation: prominence.ExamDelineation | None = None
        if args.delineation != "fixed":
            try:
                signal = load_exam_signal(h5, self.exam_idx)
                delineation = prominence.delineate_exam(signal.signal, self.timeline)
            except (ValueError, IndexError, KeyError, OSError) as exc:
                self.delineation_info["error"] = f"{type(exc).__name__}: {exc}"
        self.landmarks: np.ndarray | None = None
        self.mask_sets: dict[str, dict[str, torch.Tensor]] = {}
        if args.delineation in ("fixed", "both"):
            self.mask_sets["fixed"] = self.fixed_masks
        if delineation is None:
            return
        self.delineation_info |= {
            "n_beats": len(self.timeline.beats),
            "complete_fraction": delineation.complete_fraction,
            "region_availability_fractions": delineation.region_availability_fractions,
            "delineator_error_beats": delineation.delineator_error_beats,
        }
        self.landmarks = prominence.landmarks_array(
            delineation,
            self.timeline,
            "beat_complete" if args.availability == "beat_complete" else "per_region",
        )
        both = ("beat_complete", "per_region")
        for rule in both if args.availability == "both" else (args.availability,):
            self.mask_sets[f"prominence:{rule}"] = prominence.delineated_region_masks(
                delineation, self.timeline, rule, device
            )
            if args.delineation == "both":
                self.mask_sets[f"fixed_common:{rule}"] = prominence.fixed_common_support_masks(
                    delineation, self.timeline, self.fixed_masks, rule
                )

    @cached_property
    def deletions(self) -> dict[str, Any]:
        """Per mask variant: the empty regions, else the eight prepared deletion states."""
        coords = tl.node_coords(self.h5, self.exam_idx)
        out: dict[str, Any] = {}
        for variant, masks in self.mask_sets.items():
            empty = [r for r in regions.REGION_ORDER if not masks[r].any()]
            args = (self.inputs, masks, self.timeline, coords)
            out[variant] = (empty, [] if empty else coalition.prepare_deletions(*args))
        return out

    @cached_property
    def node_vars(self):
        return node_time.node_variables(self.timeline, self.device)

    @cached_property
    def time_baseline(self) -> torch.Tensor:
        return node_time.baseline_times(self.node_vars, self.args.time_baseline)

    @cached_property
    def equalize_rr_edit(self) -> BuiltEdit:
        return _build_edit(partial(tl.equalize_rr, self.timeline), self.device)

    @cached_property
    def rhythm_edits(self) -> dict[str, BuiltEdit]:
        timeline = self.timeline
        rng = np.random.default_rng([self.args.seed, self.exam_idx])
        makers: dict[str, Callable[[], tl.ExamTimeline | tl.Edit]] = {
            "shuffled": partial(tl.shuffled_beats, timeline, rng),
            "template": partial(tl.template_beats, timeline),
            "template_rr": partial(tl.template_beats, timeline, keep_rr=True),
        }
        for bpm in self.args.rate_bpms:
            makers[rate_key("uniform_rate", bpm)] = partial(tl.uniform_rate, timeline, bpm)
            if self.landmarks is not None:
                makers[rate_key("interval_preserving_rate", bpm)] = partial(
                    tl.interval_preserving_rate, timeline, self.landmarks, bpm
                )
        edits = {name: _build_edit(make, self.device) for name, make in makers.items()}
        return {"equalize_rr": self.equalize_rr_edit, **edits}

    @cached_property
    def segment_edits(self) -> dict[str, dict[str, BuiltEdit]]:
        variants: dict[str, np.ndarray | None] = {}
        if self.args.delineation in ("fixed", "both") or self.landmarks is None:
            variants["fixed"] = None
        if self.landmarks is not None:
            variants["prominence"] = self.landmarks
        return {
            variant: {
                f"{segment}_x{factor:g}": _build_edit(
                    partial(
                        tl.scale_segment_fixed_hr, self.timeline, segment, factor, landmarks=marks
                    ),
                    self.device,
                )
                for segment in regions.REGION_ORDER
                for factor in self.args.segment_factors
            }
            for variant, marks in variants.items()
        }


class SeedExam:
    """One seed's view of one exam, caching what several analyses share."""

    def __init__(self, ctx: ExamContext, seed: SeedModel) -> None:
        self.ctx = ctx
        self.seed = seed
        self.model = seed.model
        self.class_names = ctx.class_names
        self.base = self.logits(ctx.inputs)
        self.called = seed.called(self.base)
        self.targets = ctx.gt if ctx.gt else [int(np.argmax(self.base))]

    @torch.no_grad()
    def logits(self, inputs: dict[str, Any]) -> np.ndarray:
        return self.model(**inputs).logits[0].double().cpu().numpy()

    def by_class(self, values: Sequence[Any]) -> dict[str, Any]:
        return dict(zip(self.class_names, values, strict=True))

    def called_map(self, logits: np.ndarray) -> dict[str, bool]:
        return self.by_class([bool(v) for v in self.seed.called(logits)])

    def score_edit(self, edit: BuiltEdit) -> dict[str, Any]:
        info, inputs = edit
        if inputs is None:
            return info
        logits = self.logits(inputs)
        return {
            **info,
            "logit_delta": self.by_class((logits - self.base).tolist()),
            "called": self.called_map(logits),
        }

    @cached_property
    def attention(self) -> dict[str, torch.Tensor | None]:
        return lead_game.attention_maps(self.model, self.ctx.inputs)

    @cached_property
    def lead_game(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Lead tokens, present-lead mask and the coalition table."""
        tokens, present = lead_game.lead_tokens(self.model, self.ctx.inputs)
        return tokens, present, lead_game.coalition_table(self.model, tokens, present)

    @cached_property
    def shapley(self) -> dict[str, Any]:
        return lead_game.exact_lead_shapley(self.lead_game[2])

    @cached_property
    def region_games(self) -> dict[str, dict[str, dict[str, Any]]]:
        names = self.class_names
        roles = {c: "positive" for c in self.ctx.gt if names[c] in regions.EXPECTED_REGION}
        if self.ctx.args.include_negatives:
            roles |= {
                c: "negative"
                for c, name in enumerate(names)
                if name in regions.EXPECTED_REGION and c not in self.ctx.gt
            }
        roles = roles or {self.targets[0]: "fallback"}
        out: dict[str, dict[str, dict[str, Any]]] = {}
        for variant, (empty, prepared) in self.ctx.deletions.items():
            scored = {} if empty else coalition.score_deletions(self.model, prepared, tuple(roles))
            out[variant] = {
                names[c]: {
                    "role": role,
                    "called": bool(self.called[c]),
                    **(
                        {"error": "empty_region_mask", "empty_regions": empty}
                        if empty
                        else coalition.shapley_entry(scored[c])
                    ),
                }
                for c, role in roles.items()
            }
        return out


def _top_leads(leads: Sequence[int], values: np.ndarray, key: str, k: int = 3) -> list[dict]:
    order = [i for i in np.argsort(-values, kind="stable") if np.isfinite(values[i])][:k]
    return [{"lead": regions.LEAD_NAMES[leads[i]], key: float(values[i])} for i in order]


def _region_lifts(scores: torch.Tensor, ctx: ExamContext) -> dict[str, dict[str, float]]:
    return {
        variant: {r: regions.region_lift(scores, masks[r]) for r in regions.REGION_ORDER}
        for variant, masks in ctx.mask_sets.items()
    }


def _attention(se: SeedExam) -> dict[str, Any]:
    maps = se.attention
    weights = maps["inter_lead_per_class"]
    present = maps["lead_present"]
    assert weights is not None and present is not None
    mask = present.cpu().numpy()
    leads = np.flatnonzero(mask)
    weights_np = weights.cpu().numpy()
    out: dict[str, Any] = {
        "top_leads_by_class": {
            se.class_names[c]: _top_leads(leads, weights_np[c][mask], "weight") for c in se.targets
        },
    }
    for name in ("intra_beat", "regional_gate"):
        if (scores := maps[name]) is not None:
            out[f"{name}_region_lift"] = _region_lifts(scores, se.ctx)
    if (self_attention := maps["lead_self_attn"]) is not None:
        incoming = self_attention.cpu().numpy()[mask][:, mask].mean(axis=0)
        out["lead_self_attention_incoming"] = _top_leads(leads, incoming, "weight", k=len(leads))
    return out


def _ig(se: SeedExam) -> dict[str, Any]:
    ctx = se.ctx
    baselines: dict[str, torch.Tensor | None] = {"": None}
    if se.seed.feature_medians is not None:
        x = ctx.inputs["x"]
        baselines["feature_median"] = se.seed.feature_medians.to(x.device, x.dtype).expand_as(x)
    out: dict[str, Any] = {}
    for c in se.targets:
        name = se.class_names[c]
        entries = {}
        for key, baseline in baselines.items():
            importance, gap, completeness_gap = attribution.node_integrated_gradients(
                se.model,
                ctx.inputs,
                target_class=c,
                steps=ctx.args.ig_steps,
                baseline=baseline,
                derived_edges=ctx.timeline.representation.edge_attributes == "derived",
            )
            region = regions.EXPECTED_REGION.get(name)
            entries[key] = {
                "prediction_gap": gap,
                "completeness_gap": completeness_gap,
                "expected_region_lift": None
                if region is None
                else regions.region_lift(importance, ctx.fixed_masks[region]),
                "region_lift": _region_lifts(importance, ctx),
            }
        out[name] = entries.pop("") | entries
    return out


def _node_time(se: SeedExam) -> dict[str, Any]:
    ctx = se.ctx
    variables = ctx.node_vars
    out: dict[str, Any] = {}
    for c in se.targets:
        attr = node_time.time_amp_integrated_gradients(
            se.model,
            variables,
            ctx.time_baseline,
            torch.zeros_like(variables.amp),
            target_class=c,
            steps=ctx.args.ig_steps,
        )
        time_abs, amp_abs = float(attr.time.abs().sum()), float(attr.amp.abs().sum())
        time_sum, amp_sum = float(attr.time.sum()), float(attr.amp.sum())
        gap = attr.f_input - attr.f_baseline
        total = max(time_abs + amp_abs, 1e-12)
        out[se.class_names[c]] = {
            "time_baseline": ctx.args.time_baseline,
            "time_share": time_abs / total,
            "amp_share": amp_abs / total,
            "time_sum": time_sum,
            "amp_sum": amp_sum,
            "logit_gap": gap,
            "completeness_gap": abs((time_sum + amp_sum) - gap),
            "quadrature_miss": attr.quadrature_miss,
            "gradients": attr.gradients,
            "regional": {
                v: node_time.regional_time_amp_summary(attr, m) for v, m in ctx.mask_sets.items()
            },
        }
    return out


def _rhythm(se: SeedExam) -> dict[str, Any]:
    return {name: se.score_edit(edit) for name, edit in se.ctx.rhythm_edits.items()}


def _segment_sweep(se: SeedExam) -> dict[str, Any]:
    return {
        variant: {name: se.score_edit(edit) for name, edit in edits.items()}
        for variant, edits in se.ctx.segment_edits.items()
    }


def _lead_shapley(se: SeedExam) -> dict[str, Any]:
    game = se.shapley
    tokens, present, _ = se.lead_game
    masks = lead_game.sample_coalition_masks(present, seed=se.ctx.args.seed)
    players = present.nonzero().flatten().tolist()
    names = se.class_names
    shapley, alone = game["shapley"].numpy(), game["alone"].numpy()

    def per_lead(matrix: np.ndarray) -> dict[str, dict[str, float]]:
        return {
            name: {regions.LEAD_NAMES[p]: float(matrix[j, c]) for j, p in enumerate(players)}
            for c, name in enumerate(names)
        }

    return {
        "present_leads": [regions.LEAD_NAMES[p] for p in players],
        "efficiency_error": game["efficiency_error"],
        "factorization_gap": lead_game.check_lead_factorization(
            se.model, se.ctx.inputs, tokens, masks
        ),
        "n_factorization_coalitions": len(masks),
        "full_logits": se.by_class(game["full"].tolist()),
        "empty_logits": se.by_class(game["empty"].tolist()),
        "shapley_logit": per_lead(shapley),
        "lead_alone_logits": per_lead(alone),
        "leave_one_out_logits": per_lead(game["leave_one_out"].numpy()),
        "top_leads_by_class": {
            names[c]: _top_leads(players, shapley[:, c], "shapley_logit") for c in se.targets
        },
        "single_lead_sufficient": {
            names[c]: bool((_sigmoid(alone[:, c]) >= se.seed.thresholds[c]).any())
            for c in se.targets
        },
    }


def _lead_interactions(se: SeedExam) -> dict[str, Any]:
    _, present, values = se.lead_game
    out: dict[str, Any] = {"class_names": se.class_names}
    for key, territories in LEAD_TERRITORIES.items():
        try:
            out[key] = lead_game.lead_interactions(
                values, present, territories, include_pairs=key == "canonical"
            )
        except ValueError as exc:
            out[key] = {"error": str(exc)}
    return out


def _faithfulness(se: SeedExam) -> dict[str, Any]:
    _, present, values = se.lead_game
    weights, self_attention = se.attention["inter_lead_per_class"], se.attention["lead_self_attn"]
    assert weights is not None
    scorers = {"lead": lambda c: weights[c][present]}
    if self_attention is not None:
        incoming = self_attention.float()[present][:, present].double().mean(dim=0)
        scorers["lead_transformer"] = lambda c: incoming
    out: dict[str, Any] = {
        key: {
            se.class_names[c]: faithfulness.lead_faithfulness(
                values,
                scores(c),
                se.shapley["shapley"][:, c],
                target_class=c,
                seed=se.ctx.args.seed,
            )
            for c in se.targets
        }
        for key, scores in scorers.items()
    }
    regional: dict[str, Any] = {}
    for variant, games in se.region_games.items():
        for cname, entry in games.items():
            if "contributions_logit" not in entry:
                continue
            for scorer in ("intra_beat", "regional_gate"):
                if (scores := se.attention[scorer]) is None:
                    continue
                result = faithfulness.regional_faithfulness(
                    scores,
                    se.ctx.mask_sets[variant],
                    entry["contributions_logit"],
                    rule_out=entry["role"] == "negative",
                )
                per_class = regional.setdefault(variant, {}).setdefault(cname, {})
                per_class[scorer] = {**result, "role": entry["role"]}
    out["regional"] = regional
    return out


def _pathways(se: SeedExam) -> dict[str, Any]:
    out: dict[str, Any] = pathways.evaluate_pathway_ablations(
        se.model, se.ctx.inputs, se.class_names
    )
    info, edited = se.ctx.equalize_rr_edit
    swaps: dict[str, Any] = {}
    for swap in pathways.RHYTHM_SWAPS:
        if edited is None:
            swaps[swap] = {"error": f"equalize_rr: {info['error']}"}
            continue
        logits = pathways.swap_rhythm_pathways(se.model, se.ctx.inputs, edited, swap=swap)
        swaps[swap] = se.by_class((logits.double().cpu().numpy() - se.base).tolist())
    out["rhythm_swaps"] = swaps
    return out


ANALYSES: dict[str, Callable[[SeedExam], dict[str, Any]]] = {
    "attention": _attention,
    "ig": _ig,
    "node_time": _node_time,
    "region_shapley": lambda se: se.region_games,
    "rhythm": _rhythm,
    "segment_sweep": _segment_sweep,
    "lead_shapley": _lead_shapley,
    "lead_interactions": _lead_interactions,
    "faithfulness": _faithfulness,
    "pathways": _pathways,
}


def exam_record(se: SeedExam, analyses: Sequence[str]) -> dict[str, Any]:
    ctx = se.ctx
    fixed = ctx.fixed_masks
    record: dict[str, Any] = {
        "exam_id": ctx.exam_id,
        "exam_idx": ctx.exam_idx,
        "seed_index": se.seed.index,
        "ckpt": str(se.seed.ckpt),
        "positive_classes": [se.class_names[c] for c in ctx.gt],
        "logits": se.by_class(se.base.tolist()),
        "called": se.called_map(se.base),
        "timeline_logit_parity": float(np.abs(se.base - se.logits(ctx.timeline_inputs)).max()),
        "measured_bpm": tl.measured_heart_rate_bpm(ctx.timeline),
        "measured_rr_cv": tl.measured_rr_cv(ctx.timeline),
        "unassigned_region_node_fraction": float(
            (~(fixed["pr"] | fixed["qrs"] | fixed["t"])).float().mean()
        ),
        "delineation": ctx.delineation_info,
        "mask_variants": list(ctx.mask_sets),
    }
    for name in analyses:
        record[name] = ANALYSES[name](se)
    return record
