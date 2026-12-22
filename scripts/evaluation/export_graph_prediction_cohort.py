"""Export the predictions of one model, trained with several seeds, on one dataset."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from lynx_ecg.evaluation.cohort import Cohort
from lynx_ecg.evaluation.predict import open_checkpoint, predict, resolve_device
from lynx_ecg.training.dataset import exam_loader


def _seed_and_path(value: str) -> tuple[int, Path]:
    seed, separator, path = value.partition("=")
    if not (seed.isdigit() and separator and path):
        raise argparse.ArgumentTypeError(f"expected SEED=PATH, got {value}")
    return int(seed), Path(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--dataset-name", required=True)
    parser.add_argument("--model-name", default="Ours")
    parser.add_argument(
        "--checkpoint", action="append", required=True, type=_seed_and_path, metavar="SEED=PATH"
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=12)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    device = resolve_device(args.device)
    probs, thresholds = [], []
    for seed, path in args.checkpoint:
        checkpoint, model, dataset = open_checkpoint(path, args.dataset, device)
        if len(dataset) != dataset.file.num_exams:
            raise ValueError(f"{path} may not be scored on every exam of {args.dataset}")
        loader = exam_loader(
            dataset, device, batch_size=args.batch_size, num_workers=args.num_workers
        )
        probs.append(predict(model, loader, device, f"{args.model_name} seed {seed}").probs)
        thresholds.append(checkpoint.thresholds)
    cohort = Cohort(
        dataset=args.dataset_name,
        ids=dataset.file.exam_ids,
        labels=tuple(dataset.file.class_names),
        y_true=dataset.file.labels,
        models=(args.model_name,),
        seeds=tuple(seed for seed, _ in args.checkpoint),
        y_prob=np.stack(probs)[None],
        thresholds=np.stack(thresholds)[None],
        kinds=("graph_checkpoint_prediction",),
    )
    cohort.write(args.output, overwrite=args.overwrite)
    print(f"{args.output}: {len(cohort.seeds)} seeds, {len(cohort.ids)} exams")


if __name__ == "__main__":
    main()
