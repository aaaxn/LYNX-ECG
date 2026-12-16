from __future__ import annotations

import math

import numpy as np
import pytest

from training.bootstrap import median_iqr_ci, paired_bootstrap_model_differences

pytestmark = pytest.mark.unit


def _mean_metric(_labels: np.ndarray, scores: np.ndarray, _th: np.ndarray) -> dict[str, float]:
    return {"score_mean": float(scores.mean())}


def _cutoffs(labels: np.ndarray, model_scores: dict) -> dict[str, np.ndarray]:
    return {
        k: np.full((np.asarray(v).shape[0], labels.shape[1]), 0.5) for k, v in model_scores.items()
    }


def test_paired_bootstrap_identical_resamples_and_seed_means() -> None:
    rng = np.random.default_rng(20)
    labels = np.zeros((80, 1), dtype=np.int64)
    base = rng.normal(size=(2, 80, 1))
    scores = {"Ours": base + 0.25, "Baseline": base}
    ci = paired_bootstrap_model_differences(
        labels,
        scores,
        _cutoffs(labels, scores),
        _mean_metric,
        ["score_mean"],
        reference_model="Ours",
        n_boot=200,
        seed=4,
    )["Baseline"]["score_mean"]
    assert (ci.point, ci.lo, ci.hi, ci.n_effective) == (
        pytest.approx(0.25),
        pytest.approx(0.25),
        pytest.approx(0.25),
        200,
    )

    s2 = {
        "Ours": np.array([[[2.0]] * 4, [[4.0]] * 4]),
        "A": np.array([[[1.0]] * 4, [[2.0]] * 4]),
        "B": np.array([[[3.0]] * 4]),
    }
    l2 = np.zeros((4, 1), dtype=np.int64)
    diffs = paired_bootstrap_model_differences(
        l2, s2, _cutoffs(l2, s2), _mean_metric, ["score_mean"], reference_model="Ours", n_boot=20
    )
    assert diffs["A"]["score_mean"].point == pytest.approx(1.5) and diffs["B"][
        "score_mean"
    ].point == pytest.approx(0.0)


def test_paired_bootstrap_validation_and_median_iqr_ci() -> None:
    labels, valid = np.zeros((5, 2), dtype=np.int64), np.zeros((1, 5, 2))
    for scores, keys, match in (
        ({"Baseline": valid}, ["score_mean"], "reference_model"),
        ({"Ours": valid, "Baseline": valid[0]}, ["score_mean"], r"\[seeds, exams, classes\]"),
        ({"Ours": valid, "Baseline": np.zeros((1, 4, 2))}, ["score_mean"], "exam/class shape"),
        ({"Ours": valid, "Baseline": valid}, ["missing"], "did not return required keys"),
    ):
        with pytest.raises(ValueError, match=match):
            paired_bootstrap_model_differences(
                labels,
                scores,
                _cutoffs(labels, scores),
                _mean_metric,
                keys,
                reference_model="Ours",
                n_boot=2,
            )

    r = median_iqr_ci([1.0, 2.0, 3.0, 4.0, 5.0], n_boot=200, seed=0)
    assert (r["median"], r["q25"], r["q75"], r["n"]) == (
        pytest.approx(3.0),
        pytest.approx(2.0),
        pytest.approx(4.0),
        5,
    )
    assert r["ci_lo"] <= r["median"] <= r["ci_hi"]
    assert median_iqr_ci([1.0, np.nan, 2.0, np.inf, 3.0], n_boot=100, seed=0)["n"] == 3
    empty = median_iqr_ci([np.nan, np.inf], n_boot=100, seed=0)
    assert empty["n"] == 0 and all(
        math.isnan(empty[k]) for k in ("median", "q25", "q75", "ci_lo", "ci_hi")
    )
