from __future__ import annotations

import numpy as np
import pytest
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from training.metrics import compute_metrics, positive_calls, tune_thresholds_per_class

pytestmark = pytest.mark.integration


def _logits(probs: np.ndarray) -> np.ndarray:
    return np.log(probs / (1.0 - probs))


def test_compute_metrics_matches_sklearn_and_per_class_thresholds() -> None:
    rng = np.random.default_rng(42)
    y_true = rng.integers(0, 2, size=(200, 3))
    probs = rng.uniform(0.05, 0.95, size=(200, 3))
    thresholds = np.array([0.3, 0.5, 0.7])
    metrics = compute_metrics(
        y_true, _logits(probs), class_names=["A", "B", "C"], threshold=thresholds
    )
    y_pred = (probs >= thresholds[None, :]).astype(int)
    for i, cls in enumerate(["A", "B", "C"]):
        assert np.isclose(
            metrics[f"f1/{cls}"], f1_score(y_true[:, i], y_pred[:, i], zero_division=0)
        )
        assert np.isclose(metrics[f"auroc/{cls}"], roc_auc_score(y_true[:, i], probs[:, i]))
        assert np.isclose(
            metrics[f"pr_auc/{cls}"], average_precision_score(y_true[:, i], probs[:, i])
        )


def test_positive_calls_threshold_boundary_and_confusion_counts() -> None:
    logits = np.array([[_logits(np.float64(0.05)), _logits(np.float64(0.6)), np.nan]])
    thresholds = np.array([0.05, 0.7, 0.01])
    assert positive_calls(logits, thresholds).tolist() == [[True, False, False]]
    assert positive_calls(np.zeros((1, 2)), np.array([0.5, 0.5])).tolist() == [[True, True]]

    y_true = np.array([[1, 0], [0, 0], [1, 1], [0, 1]], dtype=np.int64)
    m = compute_metrics(
        y_true,
        np.array([[5.0, -5.0], [5.0, -5.0], [-5.0, 5.0], [-5.0, 5.0]]),
        class_names=["A", "B"],
        threshold=0.5,
    )
    assert (m["confusion/A/tp"], m["confusion/A/fp"], m["confusion/A/fn"], m["confusion/A/tn"]) == (
        1.0,
        1.0,
        1.0,
        1.0,
    )
    assert (m["confusion/B/tp"], m["confusion/B/fp"], m["confusion/B/fn"], m["confusion/B/tn"]) == (
        2.0,
        0.0,
        0.0,
        2.0,
    )


def test_compute_metrics_excludes_absent_positive_classes_from_macro_metrics() -> None:
    y_true = np.array([[1, 0, 0], [0, 1, 0], [1, 1, 0], [0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=int)
    probs = np.array(
        [
            [0.9, 0.2, 0.8],
            [0.4, 0.7, 0.6],
            [0.8, 0.6, 0.7],
            [0.2, 0.3, 0.4],
            [0.55, 0.6, 0.9],
            [0.45, 0.8, 0.2],
        ]
    )
    m = compute_metrics(y_true, _logits(probs), class_names=["alpha", "beta", "absent"])
    y_pred = (probs >= 0.5).astype(int)
    for name in ("f1", "precision", "recall", "accuracy", "auroc", "pr_auc"):
        assert np.isnan(m[f"{name}/absent"]) and np.isfinite(m[f"{name}/macro"])
    assert np.isclose(
        m["f1/macro"],
        np.mean([f1_score(y_true[:, i], y_pred[:, i], zero_division=0) for i in (0, 1)]),
    )
    assert np.isclose(
        m["precision/macro"],
        np.mean([precision_score(y_true[:, i], y_pred[:, i], zero_division=0) for i in (0, 1)]),
    )
    assert np.isclose(
        m["recall/macro"],
        np.mean([recall_score(y_true[:, i], y_pred[:, i], zero_division=0) for i in (0, 1)]),
    )
    assert np.isclose(
        m["accuracy/macro"], np.mean([accuracy_score(y_true[:, i], y_pred[:, i]) for i in (0, 1)])
    )


def test_tune_thresholds_edges_grid_parity_and_exact_optimality() -> None:
    assert np.all(
        tune_thresholds_per_class(np.zeros((0, 4)), np.zeros((0, 4), dtype=np.int64)) == 0.5
    )
    with pytest.raises(ValueError, match="binary"):
        tune_thresholds_per_class(np.zeros((2, 2)), np.array([[0, 2], [1, 0]], dtype=np.int64))

    rng = np.random.default_rng(0)
    logits = rng.normal(size=(300, 3))
    y = (rng.random((300, 3)) < 0.3).astype(np.int64)
    y[:, 2] = 0
    grid = np.arange(0.05, 0.96, 0.05)
    got = tune_thresholds_per_class(logits, y, grid=grid)
    assert got[2] == 0.5
    probs = 1.0 / (1.0 + np.exp(-logits))
    for k in (0, 1):
        best = max(
            (f1_score(y[:, k], (probs[:, k] >= t).astype(int), zero_division=0), -t) for t in grid
        )
        assert np.isclose(got[k], -best[1])

    y_rare = np.zeros((600, 1), dtype=np.int64)
    y_rare[rng.choice(600, size=12, replace=False), 0] = 1
    p_rare = np.where(
        y_rare == 1, rng.uniform(0.02, 0.04, (600, 1)), rng.uniform(0.001, 0.03, (600, 1))
    )
    tuned = tune_thresholds_per_class(_logits(p_rare), y_rare)
    assert tuned[0] < 0.05
    best_any = max(
        f1_score(y_rare[:, 0], (p_rare[:, 0] >= c).astype(int), zero_division=0)
        for c in np.unique(p_rare[:, 0])
    )
    assert f1_score(
        y_rare[:, 0], (p_rare[:, 0] >= tuned[0]).astype(int), zero_division=0
    ) == pytest.approx(best_any)


def test_brier_and_ece_calibration_bounds() -> None:
    probs = np.array([[0.9, 0.7], [0.2, 0.3]])
    y = np.array([[1, 0], [0, 1]], dtype=np.int64)
    m = compute_metrics(y, _logits(probs), class_names=["X", "Y"], threshold=0.5)
    bx, by = (
        float(np.mean((probs[:, 0] - y[:, 0]) ** 2)),
        float(np.mean((probs[:, 1] - y[:, 1]) ** 2)),
    )
    assert m["brier/X"] == pytest.approx(bx, rel=1e-6) and m["brier/macro"] == pytest.approx(
        (bx + by) / 2, rel=1e-6
    )

    rng = np.random.default_rng(42)
    p_cal = rng.uniform(0.01, 0.99, size=4000)
    y_cal = rng.binomial(1, p_cal).astype(np.int64)
    assert (
        compute_metrics(y_cal[:, None], _logits(p_cal)[:, None], class_names=["C"], threshold=0.5)[
            "ece/C"
        ]
        < 0.05
    )
    assert (
        compute_metrics(
            np.zeros((200, 1), dtype=np.int64),
            _logits(np.full((200, 1), 0.99)),
            class_names=["C"],
            threshold=0.5,
        )["ece/C"]
        > 0.90
    )
