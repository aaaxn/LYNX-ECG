"""Multi-label classification metrics: F1, AUROC, PR-AUC, Precision, Recall, Accuracy.

Both per-class and macro variants are returned. The macro is the simple mean
over classes that have at least one positive in the targets (AUROC requires
both classes); other classes contribute ``NaN`` per-class and are excluded
from the macro.

The metric dict keys follow ``<name>/<class>`` for per-class entries and
``<name>/macro`` for macro values.

Additional calibration and confusion metrics are also returned:

- ``confusion/<class>/tp|fp|fn|tn``: threshold-based confusion counts;
- ``brier/<class>`` / ``brier/macro``: mean squared error of predicted
  probabilities vs. binary targets (lower is better);
- ``ece/<class>`` / ``ece/macro``: expected calibration error (equal-width
  binning, 10 bins, one-vs-rest per class; lower is better).
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence

import numpy as np

from dataset.labels import validate_label_matrix, validate_label_names

__all__ = ["PRIMARY_METRIC_KEYS", "compute_metrics", "positive_calls", "tune_thresholds_per_class"]

PRIMARY_METRIC_KEYS: tuple[str, ...] = ("f1/macro", "auroc/macro", "pr_auc/macro")

_ECE_BINS = 10


def _rank_metrics(y: np.ndarray, probs: np.ndarray) -> tuple[float, float, float]:
    """One descending order for both curves and equal-width calibration bins."""
    order = np.argsort(probs)[::-1]
    scores = probs[order]
    target = y[order]
    ends = np.r_[np.flatnonzero(scores[:-1] != scores[1:]), scores.size - 1]
    tp = np.cumsum(target, dtype=np.int64)[ends]
    positives = tp[-1]
    negatives = scores.size - positives
    auc = ap = float("nan")
    if positives:
        precision = tp / (ends + 1)
        recall = np.r_[0.0, tp / positives]
        ap = float(np.sum(np.diff(recall) * precision))
        if negatives:
            fpr = np.r_[0.0, (ends + 1 - tp) / negatives]
            auc = float(np.trapezoid(recall, fpr))

    inner = np.linspace(0.0, 1.0, _ECE_BINS + 1)[1:-1]
    bounds = np.r_[0, np.searchsorted(scores[::-1], inner), scores.size]
    ece = 0.0
    for lo, hi in itertools.pairwise(bounds):
        if hi > lo:
            ece += abs(target[::-1][lo:hi].sum(dtype=np.float64) - scores[::-1][lo:hi].sum())
    return auc, ap, float(ece / scores.size)


def _macro(per_class_values: np.ndarray) -> float:
    finite = per_class_values[np.isfinite(per_class_values)]
    return float(finite.mean()) if finite.size > 0 else float("nan")


def _nan_without_positive_support(values: np.ndarray, positive_support: np.ndarray) -> np.ndarray:
    out = values.astype(np.float64, copy=True)
    out[~positive_support] = np.nan
    return out


def positive_calls(logits: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    """Call a class positive when its sigmoid probability reaches its threshold.

    This is the decision rule of :func:`compute_metrics`. ``thresholds`` holds
    probability cutoffs and broadcasts against ``logits``, usually on the
    trailing class axis. A NaN logit is never a positive call.
    """
    probs = 1.0 / (1.0 + np.exp(-np.asarray(logits, dtype=np.float64)))
    return probs >= thresholds


def compute_metrics(
    y_true: np.ndarray,
    logits: np.ndarray,
    *,
    class_names: Sequence[str],
    threshold: float | np.ndarray = 0.5,
) -> dict[str, float]:
    """Compute the full metric dict from binary targets and raw logits.

    Args:
        y_true: ``[N, C]`` 0/1 multi-hot targets.
        logits: ``[N, C]`` raw logits (no sigmoid applied yet).
        class_names: ``[C]`` human-readable labels for the per-class keys.
        threshold: scalar (default 0.5) or ``[C]`` per-class probability cutoff
            applied after sigmoid for F1 / Precision / Recall / Accuracy.

    Returns:
        Flat ``dict[str, float]`` with the following key families:

        * ``f1/<class>`` / ``f1/macro``: binary F1 at the applied threshold.
        * ``auroc/<class>`` / ``auroc/macro``: area under the ROC curve.
        * ``pr_auc/<class>`` / ``pr_auc/macro``: average precision (area
          under the precision-recall curve).
        * ``precision/<class>`` / ``precision/macro``: binary precision.
        * ``recall/<class>`` / ``recall/macro``: binary recall.
        * ``accuracy/<class>`` / ``accuracy/macro``: binary accuracy.
        * ``confusion/<class>/tp|fp|fn|tn``: confusion counts (as floats) at
          the applied threshold.  No macro key (counts are not averageable).
        * ``brier/<class>`` / ``brier/macro``: Brier score per class.
        * ``ece/<class>`` / ``ece/macro``: expected calibration error per
          class (equal-width binning, 10 bins).

        For ``f1``, ``precision``, ``recall``, and ``accuracy``: classes with
        no positives in ``y_true`` yield ``NaN`` and are excluded from the
        macro.  For ``auroc`` and ``pr_auc``: same rule (both are undefined
        without positive samples).

        ``brier``, ``ece``, and ``confusion`` are **not** positive-support
        masked.
    """
    try:
        y_true = np.asarray(y_true)
    except (TypeError, ValueError) as exc:
        raise ValueError("y_true must be a rank-2 array") from exc
    try:
        logits = np.asarray(logits)
    except (TypeError, ValueError) as exc:
        raise ValueError("logits must be a rank-2 array") from exc
    if y_true.ndim != 2:
        raise ValueError(f"y_true must be rank 2, got shape {y_true.shape}")
    if logits.ndim != 2:
        raise ValueError(f"logits must be rank 2, got shape {logits.shape}")
    if y_true.shape != logits.shape:
        raise ValueError(
            f"y_true and logits must share shape, got {y_true.shape} vs {logits.shape}"
        )
    class_names = validate_label_names(class_names, context="compute_metrics class names")
    if len(class_names) != y_true.shape[1]:
        raise ValueError(
            f"class_names length ({len(class_names)}) != num_classes ({y_true.shape[1]})"
        )
    y_true = validate_label_matrix(
        y_true,
        num_exams=y_true.shape[0],
        num_classes=y_true.shape[1],
        context="compute_metrics y_true",
    )

    support = y_true.sum(axis=0, dtype=np.int64)
    positive_support = support > 0

    probs = 1.0 / (1.0 + np.exp(-logits.astype(np.float64)))
    try:
        if np.isscalar(threshold):
            thresholds = np.full(y_true.shape[1], float(threshold), dtype=np.float64)
        else:
            thresholds = np.asarray(threshold, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("threshold must be numeric") from exc
    if thresholds.shape != (y_true.shape[1],):
        raise ValueError(
            f"per-class threshold must have shape ({y_true.shape[1]},), got {thresholds.shape}"
        )
    if not np.all(np.isfinite(thresholds)):
        raise ValueError("threshold values must be finite")
    if not np.all((thresholds >= 0.0) & (thresholds <= 1.0)):
        raise ValueError("threshold values must be in [0, 1]")
    if not probs.shape[0]:
        raise ValueError(
            "Found array with 0 sample(s) (shape=(0,)) while a minimum of 1 is required."
        )
    if np.isnan(probs).any():
        raise ValueError("Input contains NaN.")
    y_pred = probs >= thresholds
    predicted = y_pred.sum(axis=0)
    true_pos = (y_pred & y_true).sum(axis=0, dtype=np.int64)
    false_pos = predicted - true_pos
    false_neg = support - true_pos
    true_neg = len(y_true) - predicted - false_neg
    auroc_per_class, pr_auc_per_class, ece_per_class = np.array(
        [_rank_metrics(y_true[:, c], probs[:, c]) for c in range(len(class_names))]
    ).T
    f1_per_class = _nan_without_positive_support(
        2 * true_pos / np.maximum(predicted + support, 1), positive_support
    )
    precision_per_class = _nan_without_positive_support(
        true_pos / np.maximum(predicted, 1), positive_support
    )
    recall_per_class = _nan_without_positive_support(
        true_pos / np.maximum(support, 1), positive_support
    )
    accuracy_per_class = _nan_without_positive_support(
        (true_pos + true_neg) / len(y_true), positive_support
    )

    metrics: dict[str, float] = {}
    for name, vals in (
        ("f1", f1_per_class),
        ("auroc", auroc_per_class),
        ("pr_auc", pr_auc_per_class),
        ("precision", precision_per_class),
        ("recall", recall_per_class),
        ("accuracy", accuracy_per_class),
    ):
        for c, cls_name in enumerate(class_names):
            metrics[f"{name}/{cls_name}"] = float(vals[c])
        metrics[f"{name}/macro"] = _macro(vals)

    for c, cls_name in enumerate(class_names):
        tp, fp, fn, tn = true_pos[c], false_pos[c], false_neg[c], true_neg[c]
        metrics[f"confusion/{cls_name}/tp"] = float(tp)
        metrics[f"confusion/{cls_name}/fp"] = float(fp)
        metrics[f"confusion/{cls_name}/fn"] = float(fn)
        metrics[f"confusion/{cls_name}/tn"] = float(tn)

    brier_per_class = np.array(
        [
            float(np.mean((probs[:, c] - y_true[:, c].astype(np.float64)) ** 2))
            for c in range(len(class_names))
        ],
        dtype=np.float64,
    )
    for c, cls_name in enumerate(class_names):
        metrics[f"brier/{cls_name}"] = float(brier_per_class[c])
    metrics["brier/macro"] = float(brier_per_class.mean())

    for c, cls_name in enumerate(class_names):
        metrics[f"ece/{cls_name}"] = float(ece_per_class[c])
    metrics["ece/macro"] = _macro(ece_per_class)

    return metrics


def tune_thresholds_per_class(
    logits: np.ndarray,
    labels: np.ndarray,
    *,
    grid: np.ndarray | None = None,
) -> np.ndarray:
    """Pick the per-class probability cutoff that maximizes F1 on ``(logits, labels)``.

    Args:
        logits: ``[N, C]`` raw logits (sigmoid is applied internally).
        labels: ``[N, C]`` 0/1 multi-hot targets.
        grid: candidate cutoffs shared by every class. By default each class
            searches every distinct cut of its own probabilities exactly: the
            candidates are the midpoints between consecutive distinct
            probabilities (and half the smallest one).

    Returns:
        ``[C]`` float array. When several cutoffs reach the same best F1, the
        lowest one wins. Classes with zero positives in ``labels`` (or whose
        candidates all give F1 = 0) fall back to ``0.5``.
    """
    try:
        logits = np.asarray(logits)
    except (TypeError, ValueError) as exc:
        raise ValueError("logits must be a rank-2 array") from exc
    try:
        labels = np.asarray(labels)
    except (TypeError, ValueError) as exc:
        raise ValueError("labels must be a rank-2 array") from exc
    if logits.ndim != 2:
        raise ValueError(f"logits must be rank 2, got shape {logits.shape}")
    if labels.ndim != 2:
        raise ValueError(f"labels must be rank 2, got shape {labels.shape}")
    if logits.shape != labels.shape:
        raise ValueError(
            f"logits and labels must share shape, got {logits.shape} vs {labels.shape}"
        )
    labels = validate_label_matrix(
        labels,
        num_exams=labels.shape[0],
        num_classes=labels.shape[1],
        context="tune_thresholds_per_class labels",
    )
    shared_grid = None if grid is None else np.asarray(grid, dtype=np.float64)
    num_classes = logits.shape[1]
    best = np.full(num_classes, 0.5, dtype=np.float64)
    if logits.shape[0] == 0:
        return best
    probs = 1.0 / (1.0 + np.exp(-logits.astype(np.float64)))
    for c in range(num_classes):
        y = labels[:, c].astype(np.int64)
        total_pos = int(y.sum())
        if total_pos == 0:
            continue
        p = probs[:, c]
        order = np.argsort(p)
        p_sorted = p[order]
        y_sorted = y[order]
        cum_pos_below = np.concatenate([[0], np.cumsum(y_sorted)])
        n = p.shape[0]
        if shared_grid is None and not np.isnan(p_sorted[-1]):
            idx = np.r_[0, np.flatnonzero(p_sorted[1:] != p_sorted[:-1]) + 1]
            distinct = p_sorted[idx]
            grid = 0.5 * (distinct + np.r_[0.0, distinct[:-1]])
            rounded = np.flatnonzero(grid[1:] <= distinct[:-1]) + 1
            idx[rounded] = idx[rounded - 1]
        else:
            if shared_grid is None:
                distinct = np.unique(p_sorted)
                grid = 0.5 * (distinct + np.r_[0.0, distinct[:-1]])
            else:
                grid = shared_grid
            idx = np.searchsorted(p_sorted, grid, side="left")
        pred_pos = n - idx
        tp = (total_pos - cum_pos_below[idx]).astype(np.float64)
        fp = (pred_pos - tp).astype(np.float64)
        fn = (total_pos - tp).astype(np.float64)
        precision = np.where(tp + fp > 0, tp / np.maximum(tp + fp, 1.0), 0.0)
        recall = np.where(tp + fn > 0, tp / np.maximum(tp + fn, 1.0), 0.0)
        denom = precision + recall
        f1 = np.where(denom > 0, 2.0 * precision * recall / np.maximum(denom, 1e-12), 0.0)
        best_idx = int(np.argmax(f1))
        if f1[best_idx] > 0.0:
            best[c] = float(grid[best_idx])
    return best
