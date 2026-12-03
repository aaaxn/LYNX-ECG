"""``evaluate`` CLI: score an existing checkpoint on an HDF5 dataset.

Exit codes:
- ``0``: evaluation completed successfully.
- ``2``: invalid command-line arguments.
- Any other failure (missing file, unreadable checkpoint, dataset-checkpoint
  incompatibility, missing per-class thresholds) raises with its traceback.

Usage examples::

    # Per-class thresholds tuned on the val split and stored in the checkpoint
    # (default mode, the paper protocol):
    uv run evaluate --ckpt results/my_run/best_f1_val.pt --dataset path/to/data.h5

    # One fixed threshold for every class:
    uv run evaluate --ckpt ... --dataset ... --threshold-mode fixed --threshold 0.5

    # Oracle sweep (optimistic upper bound, NOT valid for model selection):
    uv run evaluate --ckpt ... --dataset ... --threshold-mode sweep

    # The test part of the split of the checkpoint (the test rows of its split
    # file, or the 10% test draw of split_normal), on the training HDF5 of the
    # checkpoint:
    uv run evaluate --ckpt ... --dataset path/to/train.h5 --test-part

    # Only the exams listed in a file (one exam_id per line), e.g. a subset of
    # the held-out exams of the training HDF5:
    uv run evaluate --ckpt ... --dataset ... --exam-ids test_ids.txt

    # Write metrics to JSON:
    uv run evaluate --ckpt ... --dataset ... --output metrics.json

    # Checkpoint that stores its thresholds as a NumPy array:
    uv run evaluate --ckpt ... --dataset ... --allow-legacy-numpy-thresholds

A checkpoint does not score a train or val exam of its own split. On its
training HDF5, use --test-part or an exam ID list of held-out exams.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from rich.console import Console
from rich.table import Table

from training.checkpoint import require_checkpoint_thresholds, resolve_split_record
from training.evaluate import (
    ThresholdPolicy,
    evaluate_loader,
    require_checkpoint_epoch,
    require_final_metrics,
)
from training.inference import load_checkpoint_and_dataset, resolve_device
from training.loaders import exam_loader


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="evaluate",
        description=(
            "Score an existing HierGNNModel checkpoint against an HDF5 dataset. "
            "Outputs per-class F1 / AUROC / Brier / ECE and full confusion counts, "
            "with an optional JSON report via --output."
        ),
    )
    parser.add_argument(
        "--ckpt",
        required=True,
        type=Path,
        help="Path to the checkpoint (.pt) to evaluate.",
    )
    parser.add_argument(
        "--dataset",
        required=True,
        type=Path,
        help="Path to the HDF5 dataset to score against.",
    )
    parser.add_argument(
        "--threshold-mode",
        choices=("fixed", "per_class_val", "sweep"),
        default="per_class_val",
        help=(
            "How to determine per-class classification thresholds. "
            "'per_class_val' (default, the paper protocol): use the per-class "
            "thresholds stored in the checkpoint (tuned on the validation split "
            "during training); exits 2 if the checkpoint contains none. "
            "'fixed': apply the scalar --threshold to all classes. "
            "'sweep': compute oracle F1-optimal thresholds on THIS dataset via a "
            "grid search. Clearly optimistic and NOT valid for model selection."
        ),
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Scalar threshold used when --threshold-mode is 'fixed' (default 0.5).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="DataLoader batch size (default 32).",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=4,
        help="DataLoader worker processes (default 4; use 0 for in-process loading).",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cuda", "cpu"),
        default="auto",
        help="Compute device ('auto' selects CUDA when available, default 'auto').",
    )
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--exam-ids",
        type=Path,
        default=None,
        help=(
            "Text file with one exam_id per line. Score only these exams of --dataset, "
            "for a split inside a larger file. Every listed exam must be in --dataset."
        ),
    )
    selection.add_argument(
        "--test-part",
        action="store_true",
        help=(
            "Score the test part of the split of the checkpoint: the test rows of its "
            "split file, or the 10%% test draw of split_normal. --dataset must be the "
            "file the checkpoint trained on."
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to write a JSON report.",
    )
    parser.add_argument(
        "--allow-legacy-numpy-thresholds",
        action="store_true",
        help=(
            "Load a checkpoint that stores its thresholds as a NumPy array "
            "(the checkpoints trained before dataset fingerprints)."
        ),
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the ``evaluate`` CLI.

    Loads the checkpoint and the dataset with
    :func:`training.inference.load_checkpoint_and_dataset`, then scores the
    selected exams in a single-process forward pass, with no DDP init required.

    Returns 0 on success.
    """
    args = _parse_args(argv)
    console = Console()

    device = resolve_device(args.device)

    with load_checkpoint_and_dataset(
        args.ckpt,
        args.dataset,
        device,
        allow_legacy_numpy_thresholds=args.allow_legacy_numpy_thresholds,
        exam_ids=args.exam_ids.read_text().split() if args.exam_ids is not None else None,
        test_part=args.test_part,
    ) as bundle:
        model, state, meta = bundle.model, bundle.state, bundle.meta
        split_record = resolve_split_record(state)
        if args.test_part:
            assert split_record is not None
            console.print(
                f"[bold]test part[/bold] of {split_record.name}: {len(bundle.dataset)} exams"
            )
        checkpoint_epoch = require_checkpoint_epoch(state, label=f"checkpoint {args.ckpt}")
        policy: ThresholdPolicy
        if args.threshold_mode == "fixed":
            policy = float(args.threshold)
        elif args.threshold_mode == "per_class_val":
            policy = require_checkpoint_thresholds(state, num_classes=model.num_classes)
        else:
            console.print(
                "[yellow]sweep mode:[/yellow] computing oracle per-class thresholds on this "
                "dataset. These are optimistic and NOT valid for model selection."
            )
            policy = "tune_f1"

        loader = exam_loader(
            bundle.dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
        )
        eval_report = evaluate_loader(
            model, loader, device, class_names=meta.class_names, thresholds=policy, desc="evaluate"
        )
        metrics = require_final_metrics(eval_report.metrics)
        num_exams = len(bundle.dataset)

    epoch_str = str(checkpoint_epoch)
    console.print(
        f"\n[bold]Checkpoint:[/bold] {args.ckpt}  "
        f"[bold]epoch:[/bold] {epoch_str}  "
        f"[bold]avg_loss:[/bold] {eval_report.avg_loss:.4f}  "
        f"[bold]threshold_mode:[/bold] {args.threshold_mode}"
    )

    table = Table(show_header=True, header_style="bold cyan")
    table.add_column("Class", style="dim")
    table.add_column("Threshold", justify="right")
    table.add_column("F1", justify="right")
    table.add_column("AUROC", justify="right")
    table.add_column("Precision", justify="right")
    table.add_column("Recall", justify="right")
    table.add_column("Brier", justify="right")
    table.add_column("ECE", justify="right")
    table.add_column("TP", justify="right")
    table.add_column("FP", justify="right")
    table.add_column("FN", justify="right")
    table.add_column("TN", justify="right")

    display_thresholds = list(eval_report.thresholds)

    def _fmt(v: float) -> str:
        return "NaN" if not np.isfinite(v) else f"{v:.4f}"

    for cls_name, thr in zip(meta.class_names, display_thresholds, strict=True):
        table.add_row(
            cls_name,
            f"{thr:.3f}",
            _fmt(metrics[f"f1/{cls_name}"]),
            _fmt(metrics[f"auroc/{cls_name}"]),
            _fmt(metrics[f"precision/{cls_name}"]),
            _fmt(metrics[f"recall/{cls_name}"]),
            _fmt(metrics[f"brier/{cls_name}"]),
            _fmt(metrics[f"ece/{cls_name}"]),
            str(int(metrics[f"confusion/{cls_name}/tp"])),
            str(int(metrics[f"confusion/{cls_name}/fp"])),
            str(int(metrics[f"confusion/{cls_name}/fn"])),
            str(int(metrics[f"confusion/{cls_name}/tn"])),
        )

    table.add_section()
    table.add_row(
        "[bold]macro[/bold]",
        "n/a",
        _fmt(metrics["f1/macro"]),
        _fmt(metrics["auroc/macro"]),
        _fmt(metrics["precision/macro"]),
        _fmt(metrics["recall/macro"]),
        _fmt(metrics["brier/macro"]),
        _fmt(metrics["ece/macro"]),
        "n/a",
        "n/a",
        "n/a",
        "n/a",
    )
    console.print(table)

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        report = {
            "ckpt_path": str(args.ckpt),
            "dataset": str(args.dataset),
            "exam_ids": str(args.exam_ids) if args.exam_ids is not None else None,
            "split": split_record.name if split_record is not None else None,
            "test_part": args.test_part,
            "num_exams": num_exams,
            "threshold_mode": args.threshold_mode,
            "threshold": eval_report.thresholds.tolist(),
            "epoch_at_save": checkpoint_epoch,
            "metrics": metrics,
        }
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        console.print(f"[green]✓[/green] report written to {args.output}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
