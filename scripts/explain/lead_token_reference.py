"""Fit the lead-token reference of :mod:`explain.ood` on validation exams.

Writes ``seed<S>.npz`` per checkpoint (mean and inverse covariance per lead), fitted
on a random sample of the val exams of the checkpoint's split, and
``seed<S>_holdout.json`` with the distances of other val exams, the scale of an
unedited exam. ``seed<S>_states.npz`` and ``seed<S>_states_holdout.json`` do the same
for the lead states after the lead layers (:func:`explain.lead_game.coalition_states`),
the scale on which lead subsets are compared.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import torch

from cli.run_arguments import seed_path_type
from dataset.schema import decode_vlen_str
from explain.lead_game import coalition_states, lead_tokens
from explain.ood import LeadTokenReference
from training.checkpoint import (
    reconstruct_model_from_ckpt,
    resolve_subgraph_representation,
    resolve_symmetrize_edges,
)
from training.dataset import ExamGraphDataset
from training.inference import batch_to_forward_kwargs, resolve_device
from training.loaders import exam_loader
from training.splits import read_split_file


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--runs", nargs="+", required=True, type=seed_path_type("SEED=CHECKPOINT"))
    p.add_argument("--dataset", type=Path, required=True, help="the training HDF5")
    p.add_argument("--split-file", type=Path, required=True)
    p.add_argument("--fit-exams", type=int, default=3000)
    p.add_argument("--holdout-exams", type=int, default=1000)
    p.add_argument("--device", default="auto")
    p.add_argument("--output-dir", type=Path, required=True)
    args = p.parse_args()
    device = resolve_device(args.device)
    val_ids = set(read_split_file(args.split_file).val_ids.tolist())
    with h5py.File(args.dataset, "r") as h5:
        ids = [decode_vlen_str(v) for v in h5["exam_id"][:]]
    val = np.array([i for i, e in enumerate(ids) if e in val_ids])
    pick = np.random.default_rng(0).choice(
        val, size=args.fit_exams + args.holdout_exams, replace=False
    )
    fit_idx, hold_idx = np.sort(pick[: args.fit_exams]), np.sort(pick[args.fit_exams :])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    loaded = [reconstruct_model_from_ckpt(run.path.resolve(), device=device) for run in args.runs]
    models = [model.eval() for model, _ in loaded]
    state = loaded[0][1]

    def tokens_of(indices: np.ndarray) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Lead tokens, lead states and presence of ``indices`` under every model, from
        one pass."""
        dataset = ExamGraphDataset(
            args.dataset,
            indices,
            num_leads=models[0].num_leads,
            symmetrize_edges=resolve_symmetrize_edges(state),
            subgraph_representation=resolve_subgraph_representation(state),
            beat_timing=True,
        )
        out: list[tuple[list, list, list]] = [([], [], []) for _ in models]
        with torch.no_grad():
            for batch in exam_loader(dataset, batch_size=64, shuffle=False, num_workers=8):
                kwargs = batch_to_forward_kwargs(batch.to(device))
                for model, (out_t, out_s, out_p) in zip(models, out, strict=True):
                    t, present, _ = lead_tokens(model, kwargs)
                    out_t.append(t.float().cpu().numpy())
                    out_s.append(coalition_states(model, t, present).float().cpu().numpy())
                    out_p.append(present.cpu().numpy())
        dataset.close()
        return [(np.concatenate(t), np.concatenate(s), np.concatenate(p)) for t, s, p in out]

    fit, hold = tokens_of(fit_idx), tokens_of(hold_idx)
    for run, (fit_t, fit_s, fit_p), (hold_t, hold_s, hold_p) in zip(
        args.runs, fit, hold, strict=True
    ):
        for name, fit_x, hold_x in (("", fit_t, hold_t), ("_states", fit_s, hold_s)):
            reference = LeadTokenReference.fit(fit_x, fit_p)
            reference.save(args.output_dir / f"seed{run.seed}{name}.npz")
            d = reference.distance(torch.from_numpy(hold_x), torch.from_numpy(hold_p)).numpy()
            q = np.percentile(d, [5, 25, 50, 75, 95, 99]).round(3).tolist()
            (args.output_dir / f"seed{run.seed}{name}_holdout.json").write_text(
                json.dumps(
                    {
                        "seed": run.seed,
                        "checkpoint_path": str(run.path),
                        "exams": int(d.size),
                        "percentiles_5_25_50_75_95_99": q,
                    }
                )
            )
            print(run.seed, name, q)


if __name__ == "__main__":
    main()
