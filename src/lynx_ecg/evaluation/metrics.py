"""Multi-label classification metrics, per class and as macro means."""

from __future__ import annotations

import itertools
from collections.abc import Sequence

import numpy as np
from scipy.special import expit

PRIMARY_METRICS = ("f1/macro", "auroc/macro", "pr_auc/macro")
_CALIBRATION_BINS = 10


def _score_metrics(target: np.ndarray, probs: np.ndarray) -> tuple[float, float, float, float]:
    """AUROC, average precision, calibration error and Brier score of one class."""
    order = np.argsort(probs)[::-1]
    scores, ranked = probs[order], target[order]
    ends = np.r_[np.flatnonzero(scores[:-1] != scores[1:]), scores.size - 1]
    tp = np.cumsum(ranked, dtype=np.int64)[ends]
    positives, negatives = tp[-1], scores.size - tp[-1]
    auroc = pr_auc = np.nan
    if positives:
        recall = np.r_[0.0, tp / positives]
        pr_auc = np.sum(np.diff(recall) * (tp / (ends + 1)))
        if negatives:
            auroc = np.trapezoid(recall, np.r_[0.0, (ends + 1 - tp) / negatives])
    inner = np.linspace(0.0, 1.0, _CALIBRATION_BINS + 1)[1:-1]
    bounds = np.r_[0, np.searchsorted(scores[::-1], inner), scores.size]
    gaps = [
        abs(ranked[::-1][lo:hi].sum(dtype=np.float64) - scores[::-1][lo:hi].sum())
        for lo, hi in itertools.pairwise(bounds)
        if hi > lo
    ]
    return auroc, pr_auc, sum(gaps) / scores.size, np.mean((probs - target) ** 2)


def class_metrics(
    labels: np.ndarray, probs: np.ndarray, thresholds: np.ndarray
) -> dict[str, np.ndarray]:
    """Metrics of each class. Those that need a positive exam are NaN for a class without one."""
    labels = np.asarray(labels).astype(bool)
    if not len(labels) or np.isnan(probs).any():
        raise ValueError("metrics need at least one exam and no NaN probability")
    called = probs >= thresholds
    support, predicted = labels.sum(axis=0), called.sum(axis=0)
    tp = (labels & called).sum(axis=0)
    fp, fn = predicted - tp, support - tp
    tn = len(labels) - support - fp
    target = labels.astype(np.float64)
    scores = [_score_metrics(target[:, c], probs[:, c]) for c in range(labels.shape[1])]
    auroc, pr_auc, ece, brier = np.array(scores, dtype=np.float64).T
    counted = {
        "f1": 2 * tp / np.maximum(predicted + support, 1),
        "auroc": auroc,
        "pr_auc": pr_auc,
        "precision": tp / np.maximum(predicted, 1),
        "recall": tp / np.maximum(support, 1),
        "accuracy": (tp + tn) / len(labels),
    }
    metrics = {name: np.where(support > 0, value, np.nan) for name, value in counted.items()}
    return metrics | {"brier": brier, "ece": ece, "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def macro_mean(values: np.ndarray) -> float:
    """Mean over the classes where the metric is defined."""
    defined = values[np.isfinite(values)]
    return float(defined.mean()) if defined.size else float("nan")


def compute_metrics(
    labels: np.ndarray, probs: np.ndarray, thresholds: np.ndarray, class_names: Sequence[str]
) -> dict[str, float]:
    """All metrics in one dict, with keys such as ``f1/AF``, ``f1/macro`` and ``confusion/AF/tp``."""
    metrics: dict[str, float] = {}
    for name, values in class_metrics(labels, probs, thresholds).items():
        count = name in ("tp", "fp", "fn", "tn")
        for label, value in zip(class_names, values, strict=True):
            metrics[f"confusion/{label}/{name}" if count else f"{name}/{label}"] = float(value)
        if not count:
            metrics[f"{name}/macro"] = macro_mean(values)
    return metrics


def tune_thresholds_per_class(logits: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """The probability cutoff of each class with the best F1, or 0.5 for a class without positives."""
    probs = expit(np.asarray(logits, dtype=np.float64))
    if np.isnan(probs).any():
        raise ValueError("cannot tune thresholds on NaN logits")
    best = np.full(probs.shape[1], 0.5)
    for c, target in enumerate(np.asarray(labels).T):
        positives = np.count_nonzero(target)
        if not positives:
            continue
        order = np.argsort(probs[:, c])
        ranked = probs[order, c]
        below = np.r_[0, np.cumsum(target[order] != 0)]
        first = np.r_[0, np.flatnonzero(ranked[1:] != ranked[:-1]) + 1]
        distinct = ranked[first]
        cutoffs = 0.5 * (distinct + np.r_[0.0, distinct[:-1]])
        rounded = np.flatnonzero(cutoffs[1:] <= distinct[:-1]) + 1
        first[rounded] = first[rounded - 1]  # This midpoint is the lower score, so it calls it too.
        tp = positives - below[first]
        precision, recall = tp / (len(target) - first), tp / positives
        f1 = 2.0 * precision * recall / np.maximum(precision + recall, 1e-12)
        best[c] = cutoffs[np.argmax(f1)]
    return best
