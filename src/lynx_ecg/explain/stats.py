"""Exam-level bootstrap statistics for multi-seed explainability summaries.

The resampling unit is the exam: all seeds of one exam move together, so intervals are not
narrowed by counting the same exam once per seed.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from lynx_ecg.explain.regions import REGION_ORDER

CONFIDENCE = 0.95


@dataclass(frozen=True)
class BootstrapCI:
    """A point estimate with its percentile interval.

    ``n_exams`` counts exams with a finite value, ``n_resamples`` the replicates that gave one.
    """

    point: float
    lo: float
    hi: float
    n_exams: int
    n_resamples: int


def _interval(replicates: np.ndarray) -> tuple[float, float, int]:
    finite = replicates[np.isfinite(replicates)]
    if finite.size == 0:
        return math.nan, math.nan, 0
    alpha = (1.0 - CONFIDENCE) / 2.0
    lo, hi = np.quantile(finite, [alpha, 1.0 - alpha])
    return float(lo), float(hi), int(finite.size)


def exam_bootstrap_ci(values: np.ndarray, *, n_resamples: int = 2000, seed: int = 0) -> BootstrapCI:
    """Pooled mean of ``values`` ``[E, S]`` ignoring NaN, with an exam-resampled interval."""
    finite = np.isfinite(values)
    keep = finite.any(axis=1)
    n_exams = int(keep.sum())
    if n_exams == 0:
        return BootstrapCI(math.nan, math.nan, math.nan, 0, 0)
    sums = np.where(finite, values, 0.0).sum(axis=1)[keep]
    counts = finite.sum(axis=1)[keep]
    idx = np.random.default_rng(seed).integers(0, n_exams, size=(n_resamples, n_exams))
    replicates = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)
    lo, hi, n_ok = _interval(replicates)
    return BootstrapCI(float(sums.sum() / counts.sum()), lo, hi, n_exams, n_ok)


def _crossing(bpms: np.ndarray, curve: np.ndarray, rising: bool) -> float | None:
    """The first upward, or else the last downward, crossing of one half."""
    indices = range(bpms.size - 1) if rising else range(bpms.size - 2, -1, -1)
    for j in indices:
        y0, y1 = curve[j], curve[j + 1]
        if (y0 < 0.5 <= y1) if rising else (y0 >= 0.5 > y1):
            return float(bpms[j] + (0.5 - y0) * (bpms[j + 1] - bpms[j]) / (y1 - y0))
    return None


def crossing_bpm(
    bpms: Sequence[float],
    calls: np.ndarray,
    *,
    rising: bool,
    window: tuple[float, float],
    n_resamples: int = 2000,
    seed: int = 0,
) -> BootstrapCI | None:
    """Heart rate inside ``window`` where the positive-call fraction crosses one half.

    ``calls`` ``[E, S, B]`` holds 0/1 calls, NaN where the counterfactual was infeasible. Only
    verdicts finite at every rate of the window enter, so a changing denominator cannot make a
    crossing. ``None`` when no verdict is complete or the curve never crosses.
    """
    x = np.asarray(bpms, dtype=np.float64)
    inside = (x >= window[0]) & (x <= window[1])
    if int(inside.sum()) < 2:
        return None
    x, calls = x[inside], calls[:, :, inside]
    complete = np.isfinite(calls).all(axis=2)
    sums = np.where(complete[:, :, None], calls, 0.0).sum(axis=1)
    counts = complete.sum(axis=1)
    sums, counts = sums[counts > 0], counts[counts > 0]
    n_exams = len(counts)
    if n_exams == 0:
        return None

    def curve(rows: np.ndarray) -> np.ndarray:
        return sums[rows].sum(axis=0) / counts[rows].sum()

    point = _crossing(x, curve(np.arange(n_exams)), rising)
    if point is None:
        return None
    rng = np.random.default_rng(seed)
    hits = [
        _crossing(x, curve(rng.integers(0, n_exams, size=n_exams)), rising)
        for _ in range(n_resamples)
    ]
    lo, hi, n_ok = _interval(np.array([np.nan if h is None else h for h in hits]))
    return BootstrapCI(point, lo, hi, n_exams, n_ok)


def median_iqr(values: Sequence[float]) -> dict[str, float | None]:
    """Median and quartiles; ``None`` statistics without values."""
    if not values:
        return {"median": None, "q25": None, "q75": None, "n": 0}
    q25, median, q75 = np.quantile(values, [0.25, 0.5, 0.75])
    return {"median": float(median), "q25": float(q25), "q75": float(q75), "n": len(values)}


def leader(values: Mapping[str, float]) -> str | None:
    """The key with the strictly largest finite value, or ``None`` on a tie or without one."""
    ranked = sorted(
        ((v, k) for k, v in values.items() if math.isfinite(v)), key=lambda p: p[0], reverse=True
    )
    if not ranked or (len(ranked) > 1 and ranked[0][0] == ranked[1][0]):
        return None
    return ranked[0][1]


def regional_verdict_summary(
    records: Sequence[Mapping[str, Any]], *, expected_region: str, rule_out: bool, n_seeds: int
) -> dict[str, Any]:
    """Which region leads the Shapley game of each correct verdict.

    Records hold ``exam_id``, ``correct`` and ``contributions``. The leader has the strictly
    largest deletion drop, or under ``rule_out`` the most negative one. Ties stay in
    ``n_correct``, so ``expected_leads_rate`` is conservative. An exam is *strict* when all
    ``n_seeds`` verdicts are correct and led by ``expected_region``.
    """
    sign = -1.0 if rule_out else 1.0
    leader_counts = dict.fromkeys(REGION_ORDER, 0)
    per_exam: dict[str, list[bool]] = {}
    contributions_of_correct: dict[str, list[float]] = {r: [] for r in REGION_ORDER}
    n_correct = n_ties = n_undefined = 0
    for record in records:
        found = record["contributions"]
        defined = found is not None and all(
            found.get(r) is not None and math.isfinite(found[r]) for r in REGION_ORDER
        )
        n_undefined += not defined
        hits = per_exam.setdefault(record["exam_id"], [])
        if not (record["correct"] and defined):
            hits.append(False)
            continue
        first = leader({r: sign * float(found[r]) for r in REGION_ORDER})
        hits.append(first == expected_region)
        n_correct += 1
        if first is None:
            n_ties += 1
        else:
            leader_counts[first] += 1
        for region in REGION_ORDER:
            contributions_of_correct[region].append(float(found[region]))
    expected = leader_counts[expected_region]
    return {
        "expected_region": expected_region,
        "direction": "rule_out" if rule_out else "positive",
        "n_verdicts": len(records),
        "n_undefined": n_undefined,
        "n_correct": n_correct,
        "n_ties": n_ties,
        "expected_leads_correct": expected,
        "expected_leads_rate": expected / n_correct if n_correct else None,
        "leader_counts_correct": leader_counts,
        "n_exams": len(per_exam),
        "strict_all_seed_exams": sum(all(h) and len(h) == n_seeds for h in per_exam.values()),
        "shapley_median_iqr": {r: median_iqr(v) for r, v in contributions_of_correct.items()},
    }
