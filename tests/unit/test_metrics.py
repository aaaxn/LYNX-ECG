from __future__ import annotations

import numpy as np
import pytest
from sklearn import metrics as sk

from lynx_ecg.evaluation.metrics import compute_metrics, tune_thresholds_per_class

pytestmark = pytest.mark.unit

NAMES = ("A", "B", "C")
HALF = np.full(3, 0.5)


def test_every_metric_equals_scikit_learn() -> None:
    rng = np.random.default_rng(42)
    labels = rng.integers(0, 2, size=(300, 3))
    probs = rng.uniform(size=(300, 3)).round(2)  # Rounding gives ties.
    thresholds = np.array([0.3, 0.5, 0.7])
    ours = compute_metrics(labels, probs, thresholds, NAMES)
    by_calls = {
        "f1": sk.f1_score,
        "precision": sk.precision_score,
        "recall": sk.recall_score,
        "accuracy": sk.accuracy_score,
    }
    by_score = {
        "auroc": sk.roc_auc_score,
        "pr_auc": sk.average_precision_score,
        "brier": sk.brier_score_loss,
    }
    for c, name in enumerate(NAMES):
        y, p, calls = labels[:, c], probs[:, c], probs[:, c] >= thresholds[c]
        expected = {metric: score(y, calls) for metric, score in by_calls.items()}
        expected |= {metric: score(y, p) for metric, score in by_score.items()}
        for metric, value in expected.items():
            assert ours[f"{metric}/{name}"] == pytest.approx(value, abs=1e-12), metric
        cells = [ours[f"confusion/{name}/{cell}"] for cell in ("tn", "fp", "fn", "tp")]
        assert cells == sk.confusion_matrix(y, calls).ravel().tolist()
    for metric in [*by_calls, *by_score, "ece"]:
        assert ours[f"{metric}/macro"] == pytest.approx(
            np.mean([ours[f"{metric}/{name}"] for name in NAMES])
        )


def test_a_class_without_positives_stays_out_of_the_macro_mean() -> None:
    labels = np.array([[1, 0, 0], [0, 1, 0], [1, 1, 0], [0, 0, 0]])
    probs = np.array([[0.9, 0.2, 0.8], [0.4, 0.7, 0.6], [0.8, 0.4, 0.7], [0.2, 0.3, 0.4]])
    scores = compute_metrics(labels, probs, HALF, NAMES)
    for metric in ("f1", "auroc", "pr_auc", "precision", "recall", "accuracy"):
        assert np.isnan(scores[f"{metric}/C"])
        assert scores[f"{metric}/macro"] == np.mean([scores[f"{metric}/A"], scores[f"{metric}/B"]])
    for bad_labels, bad_probs in ((labels[:0], probs[:0]), (labels, np.where(labels, np.nan, 0))):
        with pytest.raises(ValueError, match="at least one exam and no NaN"):
            compute_metrics(bad_labels, bad_probs, HALF, NAMES)


def test_calibration_error_by_hand_and_of_a_calibrated_model() -> None:
    labels, probs = np.array([[1], [0], [1], [1]]), np.array([[0.95], [0.91], [0.42], [0.48]])
    # The bin from 0.9 to 1 is off by 0.43 and the one from 0.4 to 0.5 by 0.55, two exams each.
    expected = (2 * 0.43 + 2 * 0.55) / 4
    assert compute_metrics(labels, probs, HALF[:1], "A")["ece/A"] == pytest.approx(expected)
    rng = np.random.default_rng(42)
    calibrated = rng.uniform(size=(20_000, 1))
    drawn = rng.binomial(1, calibrated)
    assert compute_metrics(drawn, calibrated, HALF[:1], "A")["ece/A"] < 0.02


def test_tuned_thresholds_reach_the_best_f1_of_any_cutoff() -> None:
    rng = np.random.default_rng(0)
    logits = np.stack([rng.normal(size=300), rng.normal(size=300).round(1) - 4], axis=1)
    labels = rng.random((300, 2)) < 1 / (1 + np.exp(-logits - [0, 2]))
    probs = 1 / (1 + np.exp(-logits))
    thresholds = tune_thresholds_per_class(logits, labels)
    for c in range(2):
        reached = sk.f1_score(labels[:, c], probs[:, c] >= thresholds[c])
        best = max(sk.f1_score(labels[:, c], probs[:, c] >= p) for p in np.unique(probs[:, c]))
        assert reached == pytest.approx(best, abs=1e-12)
    assert thresholds[1] < 0.2
    assert tune_thresholds_per_class(logits, np.zeros_like(labels)).tolist() == [0.5, 0.5]
    # The first two scores are neighboring floats, so no cutoff can tell them apart.
    neighbors = np.array([[0.0], [4.5e-16], [1.0]])
    assert tune_thresholds_per_class(neighbors, np.array([[0], [1], [1]])) == [0.25]
    with pytest.raises(ValueError, match="NaN"):
        tune_thresholds_per_class(np.array([[np.nan]]), np.array([[1]]))
