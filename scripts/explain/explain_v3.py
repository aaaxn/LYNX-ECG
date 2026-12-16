"""Native LYNX v3 explainability CLI over compact_nodes_v2 datasets and checkpoints."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import torch
from rich.console import Console
from rich.table import Table
from torch_geometric.data import Batch

from explain.attribution import integrated_gradients as node_ig
from explain.clinical_alignment import (
    FIXED_PR_WINDOW,
    FIXED_QRS_WINDOW,
    FIXED_T_WINDOW,
    region_alignment,
    region_node_mask,
    region_window,
)
from explain.coalition import evaluate_eight_state_coalitions_multiclass, exact_regional_shapley
from explain.ecg_taxonomy import MORPHOLOGY_CLASSES, TWELVE_LEAD_DISPLAY_NAMES
from explain.lead_game import (
    check_lead_factorization,
    exact_lead_shapley,
    extract_attention_summary,
    lead_tokens,
)
from explain.node_time import beat_median_times, node_variables
from explain.node_time import integrated_gradients as time_amp_ig
from explain.region_intervention import fixed_region_masks
from explain.timeline import (
    TimelineSource,
    equalize_rr,
    exact_node_coords,
    scale_rate,
    scale_segment,
    to_data,
)
from training.checkpoint import resolve_subgraph_representation
from training.inference import (
    batch_to_forward_kwargs,
    load_checkpoint_and_dataset,
    resolve_device,
    single_exam_inputs,
)

ALL_ANALYSES = ("attention", "ig", "node_time", "region_shapley", "rhythm", "lead_shapley")


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Native LYNX v3 explainability suite.")
    p.add_argument("--ckpt", required=True, type=Path)
    p.add_argument("--dataset", required=True, type=Path)
    p.add_argument("--analyses", default=",".join(ALL_ANALYSES))
    p.add_argument("--exam-ids", type=Path, default=None)
    p.add_argument("--limit", type=int, default=10)
    p.add_argument("--positives-only", action="store_true")
    p.add_argument("--ig-steps", type=int, default=32)
    p.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    p.add_argument("--output", type=Path, default=None)
    return p.parse_args(argv)


def _mean_finite(values: list[float]) -> float | None:
    arr = [v for v in values if np.isfinite(v)]
    return float(np.mean(arr)) if arr else None


def _region_lifts(scores: torch.Tensor, masks) -> dict[str, float]:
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
    order = valid[np.argsort(-values[valid])][:k]
    return [{"lead": TWELVE_LEAD_DISPLAY_NAMES[int(li)], key: float(values[li])} for li in order]


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, float):
        return obj if np.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json(v) for v in obj]
    return obj


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    analyses = tuple(a.strip() for a in args.analyses.split(",") if a.strip())
    if set(analyses) - set(ALL_ANALYSES):
        raise ValueError(f"Unknown analyses {sorted(set(analyses) - set(ALL_ANALYSES))}")

    device = resolve_device(args.device)
    exam_ids_filter = args.exam_ids.read_text().split() if args.exam_ids is not None else None

    with (
        load_checkpoint_and_dataset(
            args.ckpt, args.dataset, device, exam_ids=exam_ids_filter
        ) as bundle,
        h5py.File(args.dataset, "r") as h5,
    ):
        model, class_names = bundle.model, list(bundle.meta.class_names)
        rep = resolve_subgraph_representation(bundle.state)
        source = TimelineSource(h5, representation=rep)
        pos_list = (
            np.flatnonzero(bundle.dataset.labels.sum(axis=1) > 0).tolist()
            if args.positives_only
            else list(range(bundle.dataset.labels.shape[0]))
        )
        positions = pos_list[: args.limit] if args.limit > 0 else pos_list
        if not positions:
            raise ValueError("No exams matched the selection criteria")

        per_exam: list[dict[str, Any]] = []
        max_tl_parity = 0.0
        max_lead_gap: float | None = None
        lead_fact_exams = lead_fact_coalitions = 0
        ig_gaps: list[float] = []
        nt_gaps: list[float] = []

        for pos in positions:
            exam_idx = int(bundle.dataset.exam_indices[pos])
            inputs = single_exam_inputs(bundle.dataset, pos, device)
            timeline = source.exam(exam_idx)
            with torch.no_grad():
                base_logits = model(**inputs).logits[0]
                tl_batch = Batch.from_data_list([to_data(timeline)]).to(device)
                tl_logits = model(**batch_to_forward_kwargs(tl_batch)).logits[0]
            parity = float((base_logits - tl_logits).abs().max())
            max_tl_parity = max(max_tl_parity, parity)

            gt = np.flatnonzero(bundle.dataset.labels[pos] > 0).tolist()
            targets = gt if gt else [int(base_logits.argmax().item())]
            rpeak_t = inputs["node_rpeak_t"]
            masks = fixed_region_masks(rpeak_t)
            unassigned = float((~(masks.pr | masks.qrs | masks.t)).float().mean())
            rec: dict[str, Any] = {
                "exam_id": str(bundle.meta.exam_ids[exam_idx]),
                "exam_idx": exam_idx,
                "positive_classes": [class_names[c] for c in gt],
                "logits": {c: float(base_logits[i]) for i, c in enumerate(class_names)},
                "timeline_logit_parity": parity,
                "unassigned_region_node_fraction": unassigned,
            }

            if "attention" in analyses:
                attn = extract_attention_summary(model, inputs)
                lw = attn.inter_lead_per_class.cpu().numpy()
                lp = attn.lead_present.cpu().numpy()
                rec["attention"] = {
                    "intra_beat_region_lift": _region_lifts(attn.intra_beat_node_attention, masks),
                    "top_leads_by_class": {
                        class_names[c]: _top_leads(lw[c], "weight", present=lp) for c in targets
                    },
                }

            if "ig" in analyses:
                rec["ig"] = {}
                for c in targets:
                    res = node_ig(model, inputs, target_class=c, steps=args.ig_steps)
                    ig_gaps.append(res.completeness_gap)
                    win = region_window(class_names[c])
                    exp_lift = (
                        region_alignment(res.node_importance, region_node_mask(rpeak_t, win)).lift
                        if win is not None
                        else None
                    )
                    rec["ig"][class_names[c]] = {
                        "prediction_gap": res.prediction_gap,
                        "completeness_gap": res.completeness_gap,
                        "expected_region_lift": exp_lift,
                        "region_lift": _region_lifts(res.node_importance, masks),
                    }

            if "node_time" in analyses:
                nv = node_variables(timeline).to(device)
                t_base, a_base = beat_median_times(nv), torch.zeros_like(nv.amp)
                rec["node_time"] = {}
                for c in targets:
                    ta = time_amp_ig(
                        model,
                        nv,
                        t_base,
                        a_base,
                        target_class=c,
                        steps=args.ig_steps,
                        micro_batch=16,
                        rtol=1e-2,
                        max_gradients=max(args.ig_steps * 4, 64),
                    )
                    t_abs, a_abs = float(ta.time.abs().sum()), float(ta.amp.abs().sum())
                    t_sum, a_sum = float(ta.time.sum()), float(ta.amp.sum())
                    gap = ta.f_input - ta.f_baseline
                    comp_gap = abs((t_sum + a_sum) - gap)
                    nt_gaps.append(comp_gap)
                    tot = max(t_abs + a_abs, 1e-12)
                    rec["node_time"][class_names[c]] = {
                        "time_share": t_abs / tot,
                        "amp_share": a_abs / tot,
                        "time_sum": t_sum,
                        "amp_sum": a_sum,
                        "logit_gap": gap,
                        "completeness_gap": comp_gap,
                        "quadrature_miss": ta.quadrature_miss,
                        "gradients": ta.gradients,
                    }

            if "region_shapley" in analyses:
                morph = tuple(c for c in targets if class_names[c] in MORPHOLOGY_CLASSES) or (
                    targets[0],
                )
                coal = evaluate_eight_state_coalitions_multiclass(
                    model,
                    inputs,
                    masks,
                    target_classes=morph,
                    representation=rep,
                    exact_coords=exact_node_coords(timeline),
                    edge_attr_names=bundle.meta.edge_attr_names,
                    node_feature_names=bundle.meta.node_feature_names,
                )
                rec["region_shapley"] = {}
                for c in morph:
                    try:
                        sh = exact_regional_shapley(coal[c].score_values("logit"))
                        rec["region_shapley"][class_names[c]] = {
                            "contributions_logit": sh.contributions,
                            "joint_drop_logit": sh.joint_drop,
                            "pair_interactions_logit": sh.pair_interactions,
                        }
                    except ValueError as exc:
                        rec["region_shapley"][class_names[c]] = {"error": str(exc)}

            if "rhythm" in analyses:
                cfs = {
                    "rate_0p75x": scale_rate(timeline, 0.75),
                    "rate_1p35x": scale_rate(timeline, 1.35),
                    "equalize_rr": equalize_rr(timeline),
                    "stretch_pr_1p5x": scale_segment(
                        timeline, FIXED_PR_WINDOW.lo, FIXED_PR_WINDOW.hi, 1.5
                    ),
                    "stretch_qrs_1p5x": scale_segment(
                        timeline, FIXED_QRS_WINDOW.lo, FIXED_QRS_WINDOW.hi, 1.5
                    ),
                    "stretch_t_1p5x": scale_segment(
                        timeline, FIXED_T_WINDOW.lo, FIXED_T_WINDOW.hi, 1.5
                    ),
                }
                base_np = base_logits.cpu().numpy()
                rec["rhythm"] = {}
                with torch.no_grad():
                    for cf_name, cf_tl in cfs.items():
                        cf_b = Batch.from_data_list([to_data(cf_tl)]).to(device)
                        cf_l = model(**batch_to_forward_kwargs(cf_b)).logits[0].cpu().numpy()
                        rec["rhythm"][cf_name] = {
                            class_names[c]: float(cf_l[c] - base_np[c]) for c in targets
                        }

            if "lead_shapley" in analyses:
                tokens, present, _ = lead_tokens(model, inputs)
                ls = exact_lead_shapley(model, tokens[0], present[0])
                present_idx = present[0].nonzero().flatten()[:3]
                if present_idx.numel():
                    rows = torch.zeros(
                        (present_idx.numel(), model.num_leads), dtype=torch.bool, device=device
                    )
                    rows[torch.arange(present_idx.numel(), device=device), present_idx] = True
                    gap = check_lead_factorization(model, inputs, rows)
                    max_lead_gap = gap if max_lead_gap is None else max(max_lead_gap, gap)
                    lead_fact_exams += 1
                    lead_fact_coalitions += int(present_idx.numel())
                sh_arr = np.asarray(ls["shapley_logit"], dtype=np.float64)
                rec["lead_shapley"] = {
                    "efficiency_error": ls["efficiency_error"],
                    "top_leads_by_class": {
                        class_names[c]: _top_leads(sh_arr[:, c], "shapley_logit") for c in targets
                    },
                }
            per_exam.append(rec)

    summary = _sanitize_json(
        {
            "ckpt": str(args.ckpt),
            "dataset": str(args.dataset),
            "analyses": list(analyses),
            "n_exams": len(per_exam),
            "max_timeline_logit_parity": max_tl_parity,
            "max_lead_factorization_gap": max_lead_gap,
            "lead_factorization_exams_checked": lead_fact_exams,
            "lead_factorization_coalitions_checked": lead_fact_coalitions,
            "mean_ig_completeness_gap": _mean_finite(ig_gaps),
            "mean_node_time_completeness_gap": _mean_finite(nt_gaps),
            "exams": per_exam,
        }
    )
    console = Console()
    table = Table(title="LYNX v3 Explainability Summary", header_style="bold cyan")
    table.add_column("Metric")
    table.add_column("Value", justify="right")
    table.add_row("Exams analyzed", str(summary["n_exams"]))
    table.add_row("Max timeline logit parity", f"{max_tl_parity:.2e}")
    if "lead_shapley" in analyses and max_lead_gap is not None:
        table.add_row(
            f"Max lead factorization gap ({lead_fact_exams}e/{lead_fact_coalitions}c)",
            f"{max_lead_gap:.2e}",
        )
    if ig_gaps and summary["mean_ig_completeness_gap"] is not None:
        table.add_row("Mean IG completeness gap", f"{summary['mean_ig_completeness_gap']:.2e}")
    if nt_gaps and summary["mean_node_time_completeness_gap"] is not None:
        table.add_row(
            "Mean time/amp IG completeness", f"{summary['mean_node_time_completeness_gap']:.2e}"
        )
    console.print(table)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
