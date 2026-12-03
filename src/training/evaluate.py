"""Loader evaluation and final test evaluation.

:func:`evaluate_loader` is the single inference→metrics→threshold path shared by
the training loop's val/peek evals, the final test eval, and the ``evaluate``
CLI. :func:`evaluate_test` wraps it with checkpoint loading and the class-name
guard for the post-training test pass.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from numbers import Real
from pathlib import Path
from typing import Literal

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from training import ddp
from training.checkpoint import (
    load_checkpoint,
    load_model_state,
    require_checkpoint_thresholds,
)
from training.inference import GatheredPredictions, gather_predictions
from training.metrics import PRIMARY_METRIC_KEYS, compute_metrics, tune_thresholds_per_class

ThresholdPolicy = float | np.ndarray | Literal["tune_f1"]


def require_final_metrics(
    metrics: dict[str, float], *, label: str = "final evaluation"
) -> dict[str, float]:
    missing = [key for key in PRIMARY_METRIC_KEYS if key not in metrics]
    if missing:
        raise ValueError(f"{label} is missing required metric keys: {missing}")
    for key in PRIMARY_METRIC_KEYS:
        value = metrics[key]
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
            raise ValueError(f"{label} metric {key!r} must be a finite real number")
    return metrics


def require_checkpoint_epoch(state: dict, *, label: str = "checkpoint") -> int:
    epoch = state.get("epoch")
    if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 0:
        raise ValueError(f"{label} is missing a valid non-negative integer 'epoch'")
    return epoch


@dataclass(frozen=True)
class EvalReport:
    metrics: dict[str, float]
    avg_loss: float
    thresholds: np.ndarray


def _resolve_thresholds(
    policy: ThresholdPolicy, preds: GatheredPredictions, num_classes: int
) -> np.ndarray:
    if isinstance(policy, str):
        if policy != "tune_f1":
            raise ValueError(f"unknown threshold policy {policy!r}")
        resolved = tune_thresholds_per_class(preds.logits, preds.labels)
    elif np.isscalar(policy):
        try:
            scalar = float(policy)
        except (TypeError, ValueError) as exc:
            raise ValueError("scalar threshold must be numeric") from exc
        resolved = np.full(num_classes, scalar, dtype=np.float64)
    else:
        try:
            resolved = np.asarray(policy, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError("per-class thresholds must be numeric") from exc

    if resolved.shape != (num_classes,):
        raise ValueError(
            f"threshold policy must resolve to shape ({num_classes},), got {resolved.shape}"
        )
    if not np.all(np.isfinite(resolved)):
        raise ValueError("threshold policy must contain only finite values")
    if not np.all((resolved >= 0.0) & (resolved <= 1.0)):
        raise ValueError("threshold policy values must be in [0, 1]")
    return resolved


def evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    *,
    class_names: Sequence[str],
    thresholds: ThresholdPolicy = 0.5,
    desc: str = "eval",
) -> EvalReport:
    """Gather predictions (DDP-aware), resolve per-class thresholds, score.

    ``thresholds`` is a fixed scalar, the sentinel ``"tune_f1"`` (tune per-class
    F1-optimal cutoffs on this loader's gathered data), or an explicit ``[C]``
    array. An empty loader yields an empty metric dict while still returning a
    valid ``avg_loss`` and the resolved thresholds.
    """
    preds = gather_predictions(model, loader, device, num_classes=len(class_names), desc=desc)
    resolved = _resolve_thresholds(thresholds, preds, len(class_names))
    if preds.logits.shape[0] == 0:
        return EvalReport(metrics={}, avg_loss=preds.avg_loss, thresholds=resolved)
    metrics = compute_metrics(
        preds.labels, preds.logits, class_names=class_names, threshold=resolved
    )
    return EvalReport(metrics=metrics, avg_loss=preds.avg_loss, thresholds=resolved)


def evaluate_test(
    *,
    model: nn.Module,
    test_loader: torch.utils.data.DataLoader,
    ckpt_path: Path,
    class_names: Sequence[str],
    device: torch.device,
    out_json: Path | None = None,
) -> dict[str, float]:
    """Load ``ckpt_path`` (typically ``best_f1_val.pt``) into ``model`` and evaluate the test split.

    The test split uses the per-class thresholds that the checkpoint tuned on
    the val split. The checkpoint must carry valid cutoffs and an exactly
    matching class-name order.
    """
    state = load_checkpoint(ckpt_path)
    epoch = require_checkpoint_epoch(state, label=f"checkpoint {ckpt_path}")
    base_model = load_model_state(model, state)
    base_model.to(device)

    policy = require_checkpoint_thresholds(state, num_classes=len(class_names))
    ckpt_class_names = state.get("class_names")
    if (
        not isinstance(ckpt_class_names, Sequence)
        or isinstance(ckpt_class_names, (str, bytes))
        or list(ckpt_class_names) != list(class_names)
    ):
        raise ValueError(
            "Checkpoint class_names do not match the runtime class_names; "
            "per-class thresholds would be applied to the wrong classes. "
            f"ckpt={ckpt_class_names!r} runtime={list(class_names)}"
        )

    report = evaluate_loader(
        base_model, test_loader, device, class_names=class_names, thresholds=policy, desc="test"
    )
    require_final_metrics(report.metrics)
    if out_json is not None and ddp.is_main_process():
        out_json.parent.mkdir(parents=True, exist_ok=True)
        with out_json.open("w") as f:
            json.dump(
                {
                    "ckpt_path": str(ckpt_path),
                    "threshold": report.thresholds.tolist(),
                    "threshold_source": "ckpt",
                    "metrics": report.metrics,
                    "epoch_at_save": epoch,
                },
                f,
                indent=2,
            )
    return report.metrics
