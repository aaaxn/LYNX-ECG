from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
from scipy.special import expit

from cli.run_arguments import seed_path_type
from ecg_paired_predictions import write_paired_prediction_cohort
from training.checkpoint import require_checkpoint_thresholds
from training.inference import load_checkpoint_and_predict, resolve_device


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be >= 1")
    return parsed


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Export aligned multi-seed predictions and thresholds.")
    p.add_argument("--dataset", required=True, type=Path)
    p.add_argument("--dataset-name", required=True)
    p.add_argument("--model-name", default="Ours")
    p.add_argument(
        "--checkpoint",
        action="append",
        required=True,
        type=seed_path_type("SEED=CHECKPOINT"),
        metavar="SEED=PATH",
    )
    p.add_argument("--device", default="auto")
    p.add_argument("--batch-size", type=_positive_int, default=128)
    p.add_argument("--num-workers", type=int, default=12)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    if args.num_workers < 0:
        raise ValueError(f"--num-workers must be >= 0, got {args.num_workers}")
    if not args.model_name:
        raise ValueError("--model-name must be non-empty")

    checkpoints = tuple(args.checkpoint)
    seeds = tuple(run.seed for run in checkpoints)
    if len(set(seeds)) != len(seeds):
        raise ValueError(f"--checkpoint contains duplicate seeds: {seeds}")

    with h5py.File(args.dataset, "r") as h5:
        ids = h5["exam_id"].asstr()[:]

    device = resolve_device(args.device)
    probabilities_by_seed: list[np.ndarray] = []
    thresholds_by_seed: list[np.ndarray] = []
    sources: list[dict[str, object]] = []
    labels: tuple[str, ...] | None = None
    y_true: np.ndarray | None = None
    for run in checkpoints:
        seed, checkpoint = run.seed, run.path
        result = load_checkpoint_and_predict(
            checkpoint,
            args.dataset,
            device,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            desc=f"{args.model_name} seed {seed}",
        )
        seed_labels = tuple(result.meta.class_names)
        seed_truth = np.asarray(result.predictions.labels)
        seed_probabilities = np.asarray(
            expit(np.asarray(result.predictions.logits, dtype=np.float64))
        )
        expected_shape = (len(ids), len(seed_labels))
        if seed_truth.shape != expected_shape or seed_probabilities.shape != expected_shape:
            raise ValueError(
                f"seed {seed}: shapes truth={seed_truth.shape}, prob={seed_probabilities.shape} "
                f"must match {expected_shape}"
            )
        if labels is None:
            labels, y_true = seed_labels, seed_truth.astype(np.uint8, copy=False)
        elif seed_labels != labels or not np.array_equal(seed_truth, y_true):
            raise ValueError(f"seed {seed}: class order or target matrix differs from first seed")

        probabilities_by_seed.append(seed_probabilities)
        thresholds_by_seed.append(
            require_checkpoint_thresholds(result.state, num_classes=len(seed_labels))
        )
        sources.append(
            {"model": args.model_name, "seed": seed, "kind": "graph_checkpoint_prediction"}
        )

    assert labels is not None
    assert y_true is not None
    cohort = write_paired_prediction_cohort(
        args.output,
        dataset=args.dataset_name,
        ids=ids,
        labels=labels,
        y_true=y_true,
        models=(args.model_name,),
        seeds=seeds,
        y_prob=np.stack(probabilities_by_seed, axis=0)[None, ...],
        thresholds=np.stack(thresholds_by_seed, axis=0)[None, ...],
        sources=sources,
        overwrite=args.overwrite,
    )
    print(
        json.dumps(
            {
                "output": str(args.output),
                "dataset": cohort.dataset,
                "model": args.model_name,
                "seeds": list(cohort.seeds),
                "exams": len(cohort.ids),
                "device": str(device),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
