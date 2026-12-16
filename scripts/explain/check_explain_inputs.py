"""Check that the explanation input paths reproduce the model's logits.

1. Identity: each exam's logits from the evaluate path (``predict_on_dataset``,
   fp32 on this device) against the explain input path (``single_exam_inputs``),
   the timeline rebuild (:func:`explain.timeline.to_data`), every edit at its
   identity setting, and the lead-token path at the full lead set.
2. Lead game: the logits of random lead subsets of every size from cached lead
   tokens against the logits after deleting the other leads' beat graphs, and the
   efficiency of the exact lead Shapley values.
3. Timeline: every tensor of the timeline rebuild against the loader's item.

Prints one JSON object with the largest absolute error of each check.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import torch

from cli.run_arguments import seed_path_type
from explain.beat_edits import (
    REGION_BOUNDS,
    beat_landmarks,
    interval_preserving_rate,
    segment_amplitude,
    segment_duration,
    uniform_rate,
)
from explain.delineation_workflow import load_delineation_qc_report
from explain.lead_game import (
    check_lead_factorization,
    coalition_logits,
    exact_lead_shapley,
    lead_tokens,
)
from explain.timeline import TimelineSource, batch_logits, lay_out, to_data
from training.inference import (
    load_checkpoint_and_dataset,
    predict_on_dataset,
    resolve_device,
    single_exam_inputs,
)


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--run", required=True, type=seed_path_type("SEED=CHECKPOINT"))
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--delineation-qc", type=Path, required=True)
    p.add_argument("--exams", type=int, default=200)
    p.add_argument("--lead-exams", type=int, default=10)
    p.add_argument("--subsets-per-size", type=int, default=3)
    p.add_argument("--device", default="cpu")
    p.add_argument("--output", type=Path, required=True)
    return p


def main() -> None:
    args = _parser().parse_args()
    device = resolve_device(args.device)
    dataset_path = args.dataset.resolve()
    bundle = load_checkpoint_and_dataset(args.run.path.resolve(), dataset_path, device)
    model = bundle.model
    model.eval()
    _, preds = predict_on_dataset(model, bundle.state, dataset_path, device, num_workers=4)
    report = load_delineation_qc_report(args.delineation_qc.resolve())
    records: dict[int, list] = {}
    for record in report.records:
        records.setdefault(record.exam_idx, []).append(record)
    rng = np.random.default_rng(0)
    exams = np.sort(rng.choice(len(bundle.dataset), size=args.exams, replace=False))

    identity: dict[str, float] = {}
    timeline_fields: dict[str, float] = {}
    lead_gap, efficiency, lead_subsets = 0.0, 0.0, 0
    with bundle, h5py.File(dataset_path, "r") as h5, torch.no_grad():
        source = TimelineSource(h5)
        for n, e in enumerate(exams.tolist()):
            reference = preds.logits[e]
            timeline = source.exam(e)
            marks = beat_landmarks(records.get(e, []), timeline)
            item = bundle.dataset[e]
            rebuilt = to_data(timeline)
            for key, a in item:
                b = getattr(rebuilt, key)
                if torch.is_tensor(a):
                    gap = float((a.double() - b.double()).abs().max()) if a.numel() else 0.0
                    if a.shape != b.shape:
                        gap = float("inf")
                    timeline_fields[key] = max(timeline_fields.get(key, 0.0), gap)
            durations = {r: marks[:, j] - marks[:, i] for r, (i, j) in REGION_BOUNDS.items()}
            paths = {
                "timeline": rebuilt,
                "lay_out": to_data(timeline.with_beats(lay_out(timeline.beats, timeline.beats))),
                "uniform_rate": to_data(uniform_rate(timeline, 1.0)),
                "interval_preserving_rate": to_data(
                    interval_preserving_rate(timeline, marks, 1.0).timeline
                ),
                **{
                    f"segment_duration_{r}_{'rebuild' if rb else 'fixed'}": to_data(
                        segment_duration(timeline, marks, r, d, rebuild=rb).timeline
                    )
                    for r, d in durations.items()
                    for rb in (False, True)
                },
                **{
                    f"segment_amplitude_{r}": to_data(
                        segment_amplitude(timeline, marks, r, 1.0).timeline
                    )
                    for r in REGION_BOUNDS
                },
            }
            logits = batch_logits(model, list(paths.values()), device)
            inputs = single_exam_inputs(bundle.dataset, e, device)
            tokens, present, direct = lead_tokens(model, inputs)
            rows = {
                **dict(zip(paths, logits, strict=True)),
                "single_exam_inputs": direct[0].cpu().numpy(),
                "lead_tokens": coalition_logits(model, tokens[0], present).cpu().numpy()[0],
            }
            for name, row in rows.items():
                identity[name] = max(identity.get(name, 0.0), float(np.abs(row - reference).max()))
            if n < args.lead_exams:
                players = present[0].nonzero().flatten().tolist()
                masks = []
                for size in range(1, len(players) + 1):
                    for _ in range(args.subsets_per_size):
                        pick = rng.choice(players, size=size, replace=False)
                        mask = torch.zeros(model.num_leads, dtype=torch.bool, device=device)
                        mask[torch.as_tensor(pick, device=device)] = True
                        masks.append(mask)
                masks_t = torch.stack(masks)
                lead_gap = max(lead_gap, check_lead_factorization(model, inputs, masks_t))
                lead_subsets += masks_t.shape[0]
                game = exact_lead_shapley(model, tokens[0], present[0])
                efficiency = max(efficiency, game["efficiency_error"])
    out = {
        "seed": args.run.seed,
        "checkpoint_path": str(args.run.path.resolve()),
        "device": str(device),
        "exams": len(exams),
        "identity_max_abs_error": identity,
        "timeline_field_max_abs_error": timeline_fields,
        "lead_subset_max_abs_error": lead_gap,
        "lead_subsets_checked": lead_subsets,
        "lead_exams_checked": min(args.lead_exams, len(exams)),
        "lead_shapley_efficiency_max_abs_error": efficiency,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
