from __future__ import annotations

import math

import numpy as np
import pytest

from explain.stats import (
    BootstrapCI,
    crossing_bpm,
    exam_bootstrap_ci,
    median_iqr,
    regional_verdict_summary,
)

pytestmark = pytest.mark.unit

BPMS = (40.0, 50.0, 60.0, 80.0, 100.0, 120.0)


def test_bootstrap_ci_1d_mean_brackets_point_and_is_deterministic() -> None:
    values = np.arange(20, dtype=float)
    a = exam_bootstrap_ci(values, n_resamples=500, seed=3)
    b = exam_bootstrap_ci(values, n_resamples=500, seed=3)
    assert a == b
    assert isinstance(a, BootstrapCI)
    assert a.point == pytest.approx(9.5)
    assert a.lo <= a.point <= a.hi
    assert a.n_exams == 20 and a.n_resamples == 500
    assert exam_bootstrap_ci(values, n_resamples=500, seed=4) != a


def test_bootstrap_ci_constant_values_give_degenerate_interval() -> None:
    ci = exam_bootstrap_ci(np.full((5, 3), 2.0), n_resamples=50)
    assert (ci.point, ci.lo, ci.hi) == (2.0, 2.0, 2.0)


def test_bootstrap_ci_2d_pools_valid_seeds_and_drops_all_nan_exams() -> None:
    values = np.array([[1.0, np.nan], [0.0, 0.0], [np.nan, np.nan]])
    ci = exam_bootstrap_ci(values, n_resamples=200, seed=0)
    assert ci.point == pytest.approx(1.0 / 3.0)
    assert ci.n_exams == 2
    assert 0.0 <= ci.lo <= ci.hi <= 1.0


def test_bootstrap_ci_keeps_seeds_of_one_exam_together() -> None:
    values = np.array([[1.0, 1.0, 1.0], [0.0, 0.0, 0.0], [0.25, 0.25, 0.25]])
    got = exam_bootstrap_ci(values, n_resamples=400, seed=1)
    rng = np.random.default_rng(1)
    idx = rng.integers(0, 3, size=(400, 3))
    expected_means = values[:, 0][idx].mean(axis=1)
    lo, hi = np.quantile(expected_means, [0.025, 0.975])
    assert got.point == pytest.approx(values.mean())
    assert got.lo == pytest.approx(float(lo))
    assert got.hi == pytest.approx(float(hi))


def test_bootstrap_ci_median() -> None:
    ci = exam_bootstrap_ci(np.array([1.0, 2.0, 3.0, 100.0]), n_resamples=200, stat="median")
    assert ci.point == pytest.approx(2.5)
    assert ci.lo <= ci.hi


def test_bootstrap_ci_all_nan_is_nan_without_crash() -> None:
    ci = exam_bootstrap_ci(np.full((3, 2), np.nan), n_resamples=10)
    assert math.isnan(ci.point) and ci.n_exams == 0


@pytest.mark.parametrize(
    "kwargs",
    [{"n_resamples": 0}, {"ci": 0.0}, {"ci": 1.0}, {"stat": "mode"}],
)
def test_bootstrap_ci_rejects_bad_arguments(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        exam_bootstrap_ci(np.ones(3), **kwargs)


def test_bootstrap_ci_rejects_empty_and_bad_rank() -> None:
    with pytest.raises(ValueError, match="empty"):
        exam_bootstrap_ci(np.array([]))
    with pytest.raises(ValueError):
        exam_bootstrap_ci(np.ones((2, 2, 2)))


def _falling_calls(n_exams: int = 6) -> np.ndarray:
    cutoffs = np.linspace(55.0, 95.0, n_exams)
    calls = np.array([[float(b < c) for b in BPMS] for c in cutoffs])
    return np.stack([calls, calls], axis=1)


def test_crossing_falling_interpolates_and_brackets() -> None:
    calls = _falling_calls()
    res = crossing_bpm(BPMS, calls, n_resamples=300, seed=0)
    assert res is not None
    assert res.point == pytest.approx(60.0 + (0.5 - 5 / 6) * 20.0 / (1 / 3 - 5 / 6))
    assert res.lo <= res.point <= res.hi
    assert res.n_exams == 6


def test_crossing_linear_interpolation_exact() -> None:
    calls = np.array([[1.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
    res = crossing_bpm((40.0, 60.0, 80.0), calls, target_fraction=0.25, n_resamples=50)
    assert res is not None and res.point == pytest.approx(70.0)


def test_crossing_rising_and_wrong_direction_is_none() -> None:
    rising = 1.0 - _falling_calls()
    res = crossing_bpm(BPMS, rising, direction="rising", n_resamples=100)
    assert res is not None and 60.0 <= res.point <= 100.0
    assert crossing_bpm(BPMS, rising, direction="falling", n_resamples=100) is None


def test_crossing_requires_whole_window_feasibility_and_uses_last_falling() -> None:
    spurious = np.array([[0.0, np.nan], [0.0, np.nan], [1.0, 1.0]])
    assert crossing_bpm((80.0, 100.0), spurious, direction="rising", n_resamples=50) is None

    calls = _falling_calls()
    calls[0, :, 2] = np.nan
    res = crossing_bpm(BPMS, calls, window=(40.0, 80.0), n_resamples=100)
    assert res is not None and res.n_exams == 5 and 50.0 <= res.point <= 80.0

    multi = np.array([[1.0, 0.0, 1.0, 0.0]])
    last_fall = crossing_bpm((40.0, 50.0, 60.0, 70.0), multi, direction="falling", n_resamples=50)
    assert last_fall is not None and last_fall.point == pytest.approx(65.0)


def test_crossing_never_crossing_returns_none() -> None:
    assert crossing_bpm(BPMS, np.ones((4, len(BPMS))), n_resamples=10) is None
    assert crossing_bpm(BPMS, np.full((4, len(BPMS)), np.nan), n_resamples=10) is None


def test_crossing_validates_inputs() -> None:
    with pytest.raises(ValueError, match="strictly increasing"):
        crossing_bpm((60.0, 50.0), np.ones((2, 2)))
    with pytest.raises(ValueError, match="rates"):
        crossing_bpm(BPMS, np.ones((2, 3)))
    with pytest.raises(ValueError, match="direction"):
        crossing_bpm(BPMS, np.ones((2, len(BPMS))), direction="up")  # type: ignore[arg-type]


def test_median_iqr() -> None:
    out = median_iqr([1.0, 2.0, 3.0, 4.0, 5.0, float("nan")])
    assert out == {"median": 3.0, "q25": 2.0, "q75": 4.0, "n": 5}
    assert median_iqr([]) == {"median": None, "q25": None, "q75": None, "n": 0}


def _rec(exam: str, seed: int, correct: bool, pr: float, qrs: float, t: float) -> dict:
    return {
        "exam_id": exam,
        "seed": seed,
        "correct": correct,
        "contributions": {"pr": pr, "qrs": qrs, "t": t},
    }


def test_regional_verdict_summary_counts_leaders_and_strict_exams() -> None:
    records = [
        _rec("a", 0, True, 2.0, 0.5, 0.1),
        _rec("a", 1, True, 1.5, 0.2, 0.0),
        _rec("b", 0, True, 0.1, 1.0, 0.0),
        _rec("b", 1, True, 3.0, 1.0, 0.0),
        _rec("c", 0, False, 9.0, 0.0, 0.0),
        _rec("c", 1, True, 1.0, 0.0, 0.0),
    ]
    out = regional_verdict_summary(records, expected_region="pr")
    assert out["n_verdicts"] == 6
    assert out["n_correct"] == 5
    assert out["leader_counts_correct"] == {"pr": 4, "qrs": 1, "t": 0}
    assert out["expected_leads_correct"] == 4
    assert out["expected_leads_rate"] == pytest.approx(0.8)
    assert out["n_exams"] == 3
    assert out["strict_all_seed_exams"] == 1
    pr = out["shapley_median_iqr"]["pr"]
    assert pr["n"] == 5 and pr["median"] == pytest.approx(1.5)


def test_regional_verdict_summary_without_correct_verdicts() -> None:
    out = regional_verdict_summary([_rec("a", 0, False, 1.0, 0.0, 0.0)], expected_region="qrs")
    assert out["n_correct"] == 0
    assert out["expected_leads_rate"] is None
    assert out["strict_all_seed_exams"] == 0
    assert out["shapley_median_iqr"]["qrs"]["n"] == 0


def test_regional_verdict_summary_rule_out_ties_and_expected_seeds() -> None:
    rule_out_recs = [
        _rec("a", 0, True, -2.0, 0.2, 0.5),
        _rec("a", 1, True, -1.5, 0.1, 0.4),
        _rec("b", 0, True, 0.0, 0.0, 0.0),
        _rec("b", 1, True, -1.0, 0.0, 0.0),
    ]
    out = regional_verdict_summary(
        rule_out_recs, expected_region="pr", direction="rule_out", expected_n_seeds=2
    )
    assert out["direction"] == "rule_out"
    assert out["n_correct"] == 4
    assert out["n_ties"] == 1
    assert out["expected_leads_correct"] == 3
    assert out["strict_all_seed_exams"] == 1
    assert out["shapley_median_iqr"]["pr"]["median"] == pytest.approx(-1.25)

    partial = regional_verdict_summary(
        [_rec("a", 0, True, 2.0, 0.1, 0.0)], expected_region="pr", expected_n_seeds=2
    )
    assert partial["strict_all_seed_exams"] == 0


def test_regional_verdict_summary_rejects_unknown_region() -> None:
    with pytest.raises(ValueError):
        regional_verdict_summary([], expected_region="st")
