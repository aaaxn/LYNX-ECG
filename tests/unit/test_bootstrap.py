from __future__ import annotations

import math

import numpy as np
import pytest

from training.bootstrap import (
    bootstrap_scalar_ci,
    median_iqr_ci,
    paired_bootstrap_model_differences,
)

pytestmark = pytest.mark.unit


def _score_mean_metric(
    labels: np.ndarray, scores: np.ndarray, thresholds: np.ndarray
) -> dict[str, float]:
    del labels, thresholds
    return {"score_mean": float(scores.mean())}


def _cutoffs(labels: np.ndarray, model_scores: dict) -> dict[str, np.ndarray]:
    return {
        name: np.full((np.asarray(scores).shape[0], labels.shape[1]), 0.5)
        for name, scores in model_scores.items()
    }


def test_paired_bootstrap_uses_identical_exam_resamples():
    rng = np.random.default_rng(20)
    labels = np.zeros((80, 1), dtype=np.int64)
    baseline = rng.normal(size=(2, 80, 1))
    ours = baseline + 0.25

    differences = paired_bootstrap_model_differences(
        labels,
        {"Ours": ours, "Baseline": baseline},
        _cutoffs(labels, {"Ours": ours, "Baseline": baseline}),
        _score_mean_metric,
        ["score_mean"],
        reference_model="Ours",
        n_boot=300,
        seed=4,
    )

    ci = differences["Baseline"]["score_mean"]
    assert ci.point == pytest.approx(0.25)
    assert ci.lo == pytest.approx(0.25)
    assert ci.hi == pytest.approx(0.25)
    assert ci.n_effective == 300


def test_paired_bootstrap_point_is_difference_between_seed_means():
    labels = np.zeros((4, 1), dtype=np.int64)
    scores = {
        "Ours": np.array([[[2.0]] * 4, [[4.0]] * 4]),
        "A": np.array([[[1.0]] * 4, [[2.0]] * 4]),
        "B": np.array([[[3.0]] * 4]),
    }

    differences = paired_bootstrap_model_differences(
        labels,
        scores,
        _cutoffs(labels, scores),
        _score_mean_metric,
        ["score_mean"],
        reference_model="Ours",
        n_boot=20,
    )

    assert differences["A"]["score_mean"].point == pytest.approx(1.5)
    assert differences["B"]["score_mean"].point == pytest.approx(0.0)
    assert set(differences) == {"A", "B"}


def test_paired_bootstrap_validates_model_score_shapes_and_reference():
    labels = np.zeros((5, 2), dtype=np.int64)
    valid = np.zeros((1, 5, 2), dtype=np.float64)

    with pytest.raises(ValueError, match="reference_model"):
        paired_bootstrap_model_differences(
            labels,
            {"Baseline": valid},
            _cutoffs(labels, {"Baseline": valid}),
            _score_mean_metric,
            ["score_mean"],
            reference_model="Ours",
        )
    with pytest.raises(ValueError, match=r"\[seeds, exams, classes\]"):
        paired_bootstrap_model_differences(
            labels,
            {"Ours": valid, "Baseline": valid[0]},
            _cutoffs(labels, {"Ours": valid, "Baseline": valid[0]}),
            _score_mean_metric,
            ["score_mean"],
            reference_model="Ours",
        )
    with pytest.raises(ValueError, match="exam/class shape"):
        paired_bootstrap_model_differences(
            labels,
            {"Ours": valid, "Baseline": np.zeros((1, 4, 2))},
            _cutoffs(labels, {"Ours": valid, "Baseline": np.zeros((1, 4, 2))}),
            _score_mean_metric,
            ["score_mean"],
            reference_model="Ours",
        )
    with pytest.raises(ValueError, match="did not return required keys"):
        paired_bootstrap_model_differences(
            labels,
            {"Ours": valid, "Baseline": valid},
            _cutoffs(labels, {"Ours": valid, "Baseline": valid}),
            _score_mean_metric,
            ["missing"],
            reference_model="Ours",
            n_boot=2,
        )


def test_scalar_point_is_full_sample_mean():
    rng = np.random.default_rng(0)
    values = rng.standard_normal(300)
    ci = bootstrap_scalar_ci(values, n_boot=300, seed=0)
    assert ci.point == pytest.approx(float(values.mean()))
    assert ci.n_effective == 300


def test_scalar_point_matches_median_statistic():
    rng = np.random.default_rng(1)
    values = rng.standard_normal(201)
    ci = bootstrap_scalar_ci(values, statistic=np.median, n_boot=300, seed=0)
    assert ci.point == pytest.approx(float(np.median(values)))


def test_scalar_ci_orders_and_brackets_mean_of_known_dist():
    rng = np.random.default_rng(2)
    values = rng.random(2000)
    ci = bootstrap_scalar_ci(values, n_boot=1000, seed=0)
    assert ci.lo < ci.hi
    assert ci.lo <= 0.5 <= ci.hi


def test_scalar_ci_narrows_with_more_data():
    rng = np.random.default_rng(3)
    small = bootstrap_scalar_ci(rng.standard_normal(30), n_boot=500, seed=0)
    big = bootstrap_scalar_ci(rng.standard_normal(3000), n_boot=500, seed=0)
    assert (big.hi - big.lo) < (small.hi - small.lo)


def test_scalar_drops_nonfinite():
    values = np.array([1.0, 2.0, np.nan, 3.0, np.inf])
    ci = bootstrap_scalar_ci(values, n_boot=100, seed=0)
    assert ci.n_effective == 3
    assert ci.point == pytest.approx(2.0)


def test_scalar_reproducible_with_seed():
    rng = np.random.default_rng(4)
    values = rng.standard_normal(120)
    a = bootstrap_scalar_ci(values, n_boot=300, seed=9)
    b = bootstrap_scalar_ci(values, n_boot=300, seed=9)
    assert (a.lo, a.hi, a.point) == (b.lo, b.hi, b.point)


def test_scalar_validation_errors():
    with pytest.raises(ValueError, match="empty"):
        bootstrap_scalar_ci(np.array([]), n_boot=10)
    with pytest.raises(ValueError, match="empty"):
        bootstrap_scalar_ci(np.array([np.nan, np.inf]), n_boot=10)
    with pytest.raises(ValueError, match="n_boot"):
        bootstrap_scalar_ci(np.arange(5.0), n_boot=0)
    with pytest.raises(ValueError, match="alpha"):
        bootstrap_scalar_ci(np.arange(5.0), alpha=0.0)


def test_median_iqr_ci_fields_and_median():
    values = [1.0, 2.0, 3.0, 4.0, 5.0]
    r = median_iqr_ci(values, n_boot=200, seed=0)
    assert set(r) == {"median", "q25", "q75", "ci_lo", "ci_hi", "n"}
    assert r["median"] == pytest.approx(3.0)
    assert r["q25"] == pytest.approx(2.0)
    assert r["q75"] == pytest.approx(4.0)
    assert r["ci_lo"] <= r["median"] <= r["ci_hi"]
    assert r["n"] == 5


def test_median_iqr_ci_drops_nonfinite():
    r = median_iqr_ci([1.0, np.nan, 2.0, np.inf, 3.0], n_boot=100, seed=0)
    assert r["n"] == 3
    assert r["median"] == pytest.approx(2.0)


def test_median_iqr_ci_empty_is_nan_with_zero_n():
    r = median_iqr_ci([np.nan, np.inf], n_boot=100, seed=0)
    assert r["n"] == 0
    assert all(math.isnan(r[k]) for k in ("median", "q25", "q75", "ci_lo", "ci_hi"))


def test_median_iqr_ci_matches_scalar_ci_median_bounds():
    rng = np.random.default_rng(7)
    values = rng.standard_normal(80)
    r = median_iqr_ci(values, n_boot=300, seed=3)
    ci = bootstrap_scalar_ci(values, statistic=np.median, n_boot=300, seed=3)
    assert (r["ci_lo"], r["ci_hi"]) == (ci.lo, ci.hi)


def test_scalar_vectorized_matches_loop_path_exactly():
    rng = np.random.default_rng(12)
    values = rng.standard_normal(500)
    looped = bootstrap_scalar_ci(
        values, statistic=np.median, n_boot=4000, seed=13, statistic_axis=False
    )
    vectorized = bootstrap_scalar_ci(
        values, statistic=np.median, n_boot=4000, seed=13, statistic_axis=True
    )
    assert looped == vectorized
