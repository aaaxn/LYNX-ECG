"""``evaluate``: score a checkpoint on a graph HDF5."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from rich.console import Console
from rich.table import Table

from lynx_ecg.evaluation.predict import evaluate, open_checkpoint, resolve_device
from lynx_ecg.files import write_json_atomic
from lynx_ecg.training.dataset import exam_loader

_COLUMNS = ("f1", "auroc", "pr_auc", "precision", "recall", "brier", "ece")


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="evaluate", description=__doc__)
    parser.add_argument("--ckpt", required=True, type=Path)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument(
        "--threshold-mode",
        choices=("fixed", "per_class_val"),
        default="per_class_val",
        help="the thresholds of the checkpoint, tuned on validation (default), or --threshold",
    )
    parser.add_argument("--threshold", type=float, default=0.5, help="used by 'fixed'")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=12)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    exams = parser.add_mutually_exclusive_group()
    exams.add_argument("--exam-ids", type=Path, help="score only the exams of this text file")
    exams.add_argument(
        "--test-part",
        action="store_true",
        help="score the test part of the split; --dataset must be the training file",
    )
    parser.add_argument("--output", type=Path, help="JSON report")
    args = parser.parse_args(argv)
    if not 0 <= args.threshold <= 1:
        parser.error(f"--threshold must be from 0 to 1, got {args.threshold}")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    device = resolve_device(args.device)
    exam_ids = args.exam_ids and args.exam_ids.read_text().split()
    checkpoint, model, dataset = open_checkpoint(
        args.ckpt, args.dataset, device, exam_ids=exam_ids, test_part=args.test_part
    )
    names, split = dataset.file.class_names, checkpoint.data.split
    thresholds = checkpoint.thresholds
    if args.threshold_mode == "fixed":
        thresholds = np.full(len(names), args.threshold)
    loader = exam_loader(dataset, device, batch_size=args.batch_size, num_workers=args.num_workers)
    report = evaluate(model, loader, device, names, thresholds=thresholds)
    report.require_finite()

    metrics = report.metrics
    title = f"{args.ckpt}, epoch {checkpoint.epoch}, {len(dataset)} exams, loss {report.loss:.4f}"
    table = Table("class", "threshold", *_COLUMNS, "tp", "fp", "fn", "tn", title=title)
    for name, cutoff in zip(names, thresholds, strict=True):
        counts = (f"{metrics[f'confusion/{name}/{cell}']:.0f}" for cell in ("tp", "fp", "fn", "tn"))
        scores = (f"{metrics[f'{column}/{name}']:.4f}" for column in _COLUMNS)
        table.add_row(name, f"{cutoff:.3f}", *scores, *counts)
    table.add_section()
    table.add_row("macro", "", *(f"{metrics[f'{column}/macro']:.4f}" for column in _COLUMNS))
    Console().print(table)
    if args.output is not None:
        payload = {
            "ckpt_path": str(args.ckpt),
            "dataset": str(args.dataset),
            "exam_ids": args.exam_ids and str(args.exam_ids),
            "split": split and split.name,
            "test_part": args.test_part,
            "num_exams": len(dataset),
            "threshold_mode": args.threshold_mode,
            "threshold": thresholds.tolist(),
            "epoch_at_save": checkpoint.epoch,
            "metrics": metrics,
        }
        write_json_atomic(args.output, payload, overwrite=True)
        print(f"report written to {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
