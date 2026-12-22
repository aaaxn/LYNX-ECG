"""Exam bootstrap, rate crossings and regional verdict counts."""

from __future__ import annotations

import math

import numpy as np
import pytest

from lynx_ecg.explain.stats import crossing_bpm, exam_bootstrap_ci, regional_verdict_summary

pytestmark = pytest.mark.unit


def test_bootstrap_pools_finite_seeds_and_resamples_whole_exams() -> None:
    values = np.array([[1.0, 1.0], [0.0, np.nan], [np.nan, np.nan]])
    ci = exam_bootstrap_ci(values, n_resamples=200)
    assert ci.point == pytest.approx(2 / 3) and ci.n_exams == 2
    assert 0 <= ci.lo <= ci.point <= ci.hi <= 1
    assert ci == exam_bootstrap_ci(values, n_resamples=200)
    seeds = exam_bootstrap_ci(np.array([[1.0] * 9, [0.0] * 9]), n_resamples=500)
    assert (seeds.lo, seeds.hi) == (0.0, 1.0)
    empty = exam_bootstrap_ci(np.full((2, 2), np.nan))
    assert empty.n_exams == 0 and math.isnan(empty.point)


def test_crossing_interpolates_in_the_window_on_complete_verdicts() -> None:
    bpms = [40, 60, 80, 100]
    falling = np.array([[1, 0.8, 0.2, 1]])[:, None, :]
    found = crossing_bpm(bpms, falling, rising=False, window=(40, 80), n_resamples=20)
    assert found is not None and found.point == pytest.approx(70.0)
    assert crossing_bpm(bpms, falling, rising=True, window=(40, 80)) is None
    rising = crossing_bpm(bpms, falling, rising=True, window=(60, 100), n_resamples=20)
    assert rising is not None and rising.point == pytest.approx(87.5)
    gaps = np.array([[1, np.nan, 0, 0], [1, 0, 0, 0]])[:, None, :]
    found = crossing_bpm(bpms, gaps, rising=False, window=(40, 80), n_resamples=20)
    assert found is not None and found.n_exams == 1 and found.point == pytest.approx(50.0)
    assert crossing_bpm(bpms, falling, rising=False, window=(90, 100)) is None


def test_regional_verdicts_count_leaders_ties_and_strict_exams() -> None:
    def record(exam: str, pr: float, qrs: float, correct: bool = True) -> dict:
        contributions = {"pr": pr, "qrs": qrs, "t": 0.0}
        return {"exam_id": exam, "correct": correct, "contributions": contributions}

    records = [
        record("a", 2, 1),
        record("a", 3, 1),
        record("b", 1, 1),
        record("c", 5, 0, correct=False),
        {"exam_id": "d", "correct": True, "contributions": None},
    ]
    out = regional_verdict_summary(records, expected_region="pr", rule_out=False, n_seeds=2)
    assert (out["n_verdicts"], out["n_correct"], out["n_ties"], out["n_undefined"]) == (5, 3, 1, 1)
    assert out["expected_leads_rate"] == pytest.approx(2 / 3)
    assert (out["n_exams"], out["strict_all_seed_exams"]) == (4, 1)
    assert out["shapley_median_iqr"]["pr"]["median"] == 2
    out = regional_verdict_summary(
        [record("a", -2, 1)], expected_region="pr", rule_out=True, n_seeds=1
    )
    assert out["direction"] == "rule_out" and out["expected_leads_correct"] == 1
