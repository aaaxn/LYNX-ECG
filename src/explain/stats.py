"""Exam-level bootstrap statistics for multi-seed explainability summaries.

Every resampling unit is an exam: all seeds (model replicates) of one exam move
together, so the confidence intervals reflect exam-to-exam variation and are not
narrowed by counting the same exam once per seed.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from explain.ecg_taxonomy import REGION_ORDER

__all__ = [
    "BootstrapCI",
    "crossing_bpm",
    "exam_bootstrap_ci",
    "median_iqr",
    "regional_verdict_summary",
]


@dataclass(frozen=True)
class BootstrapCI:
    """A point estimate with a percentile bootstrap interval.

    ``n_exams`` counts exams with at least one finite value; ``n_resamples`` counts
    bootstrap replicates that produced a finite statistic.
    """

    point: float
    lo: float
    hi: float
    n_exams: int
    n_resamples: int


def _check_bootstrap_args(n_resamples: int, ci: float) -> None:
    if n_resamples < 1:
        raise ValueError(f"n_resamples must be >= 1, got {n_resamples}")
    if not 0.0 < ci < 1.0:
        raise ValueError(f"ci must be in (0, 1), got {ci}")


def _interval(replicates: np.ndarray, ci: float) -> tuple[float, float, int]:
    finite = replicates[np.isfinite(replicates)]
    if finite.size == 0:
        return math.nan, math.nan, 0
    alpha = (1.0 - ci) / 2.0
    lo, hi = np.quantile(finite, [alpha, 1.0 - alpha])
    return float(lo), float(hi), int(finite.size)


def _exam_matrix(values: np.ndarray, *, trailing: int) -> np.ndarray:
    """``values`` as float64 ``[E, S, ...]`` with ``trailing`` axes after the seed axis."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("values must not be empty")
    if arr.ndim == 1 + trailing:
        arr = np.expand_dims(arr, axis=1)
    if arr.ndim != 2 + trailing:
        raise ValueError(f"expected {1 + trailing} or {2 + trailing} dims, got shape {arr.shape}")
    return arr


def exam_bootstrap_ci(
    values: np.ndarray,
    *,
    n_resamples: int = 2000,
    ci: float = 0.95,
    seed: int = 0,
    stat: Literal["mean", "median"] = "mean",
) -> BootstrapCI:
    """Pooled ``stat`` of ``values`` ``[E]`` or ``[E, S]`` with an exam-resampled interval.

    NaN entries are ignored; exams without any finite value are dropped before
    resampling. With no finite value at all the result is NaN with ``n_exams == 0``.
    """
    _check_bootstrap_args(n_resamples, ci)
    if stat not in ("mean", "median"):
        raise ValueError(f"stat must be 'mean' or 'median', got {stat!r}")
    arr = _exam_matrix(values, trailing=0)
    arr = arr[np.isfinite(arr).any(axis=1)]
    n_exams = int(arr.shape[0])
    if n_exams == 0:
        return BootstrapCI(math.nan, math.nan, math.nan, 0, 0)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_exams, size=(n_resamples, n_exams))
    if stat == "mean":
        finite = np.isfinite(arr)
        sums = np.where(finite, arr, 0.0).sum(axis=1)
        counts = finite.sum(axis=1)
        point = float(sums.sum() / counts.sum())
        replicates = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)
    else:
        point = float(np.nanmedian(arr))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            replicates = np.nanmedian(arr[idx].reshape(n_resamples, -1), axis=1)
    lo, hi, n_ok = _interval(replicates, ci)
    return BootstrapCI(point, lo, hi, n_exams, n_ok)


def _crossing(bpms: np.ndarray, curve: np.ndarray, target: float, direction: str) -> float | None:
    keep = np.isfinite(curve)
    x, y = bpms[keep], curve[keep]
    indices = range(x.size - 2, -1, -1) if direction == "falling" else range(x.size - 1)
    for j in indices:
        y0, y1 = y[j], y[j + 1]
        crosses = y0 >= target > y1 if direction == "falling" else y0 < target <= y1
        if crosses:
            return float(x[j] + (target - y0) * (x[j + 1] - x[j]) / (y1 - y0))
    return None


def crossing_bpm(
    bpms: Sequence[float],
    call_matrix: np.ndarray,
    *,
    target_fraction: float = 0.5,
    direction: Literal["falling", "rising"] = "falling",
    window: tuple[float, float] | None = None,
    n_resamples: int = 2000,
    seed: int = 0,
    ci: float = 0.95,
) -> BootstrapCI | None:
    """Heart rate where the positive-call fraction crosses ``target_fraction``.

    ``call_matrix`` is ``[E, S, B]`` (or ``[E, B]``) of 0/1 calls, NaN where the
    counterfactual was infeasible. Only ``(exam, seed)`` verdicts finite at every rate
    in ``window`` (or all of ``bpms`` when ``window`` is ``None``) enter the curve so
    changing feasibility denominators cannot induce spurious crossings. ``falling``
    returns the last downward crossing as rate rises (matching v1 SB); ``rising``
    returns the first upward crossing (ST). Returns ``None`` when the cohort is empty
    or the point curve never crosses.
    """
    _check_bootstrap_args(n_resamples, ci)
    if direction not in ("falling", "rising"):
        raise ValueError(f"direction must be 'falling' or 'rising', got {direction!r}")
    if not 0.0 < target_fraction < 1.0:
        raise ValueError(f"target_fraction must be in (0, 1), got {target_fraction}")
    x = np.asarray(bpms, dtype=np.float64)
    if x.ndim != 1 or x.size < 2 or not np.all(np.isfinite(x)) or not np.all(np.diff(x) > 0):
        raise ValueError(
            "bpms must be a finite, strictly increasing sequence of at least two rates"
        )
    arr = _exam_matrix(call_matrix, trailing=1)
    if arr.shape[2] != x.size:
        raise ValueError(f"call_matrix has {arr.shape[2]} rates, bpms has {x.size}")

    if window is not None:
        lo_w, hi_w = window
        if lo_w >= hi_w:
            raise ValueError(f"window must satisfy lo < hi, got {window!r}")
        in_win = (x >= lo_w) & (x <= hi_w)
        if int(in_win.sum()) < 2:
            return None
        x = x[in_win]
        arr = arr[:, :, in_win]

    complete = np.isfinite(arr).all(axis=2)
    sums = np.where(complete[:, :, None], arr, 0.0).sum(axis=1)
    counts = complete.sum(axis=1)
    valid_exams = counts > 0
    sums, counts = sums[valid_exams], counts[valid_exams]
    n_exams = int(sums.shape[0])
    if n_exams == 0:
        return None

    def curve(rows: np.ndarray) -> np.ndarray:
        return sums[rows].sum(axis=0) / counts[rows].sum()

    point = _crossing(x, curve(np.arange(n_exams)), target_fraction, direction)
    if point is None:
        return None
    rng = np.random.default_rng(seed)
    replicates = np.full(n_resamples, np.nan)
    for r in range(n_resamples):
        hit = _crossing(
            x, curve(rng.integers(0, n_exams, size=n_exams)), target_fraction, direction
        )
        if hit is not None:
            replicates[r] = hit
    lo, hi, n_ok = _interval(replicates, ci)
    return BootstrapCI(point, lo, hi, n_exams, n_ok)


def median_iqr(values: Sequence[float]) -> dict[str, float | None]:
    """Median and quartiles over the finite ``values``; ``None`` statistics when there are none."""
    arr = np.asarray(list(values), dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {"median": None, "q25": None, "q75": None, "n": 0}
    q25, med, q75 = np.quantile(arr, [0.25, 0.5, 0.75])
    return {"median": float(med), "q25": float(q25), "q75": float(q75), "n": int(arr.size)}


def _leader(contributions: Mapping[str, float] | None, *, sign: float = 1.0) -> str | None:
    if not contributions:
        return None
    scored = [
        (sign * float(contributions[r]), r)
        for r in REGION_ORDER
        if r in contributions and math.isfinite(float(contributions[r]))
    ]
    if not scored:
        return None
    scored.sort(key=lambda pair: pair[0], reverse=True)
    if len(scored) >= 2 and scored[0][0] == scored[1][0]:
        return None
    return scored[0][1]


def regional_verdict_summary(
    records: Sequence[Mapping[str, Any]],
    *,
    expected_region: str,
    direction: Literal["positive", "rule_out"] = "positive",
    expected_n_seeds: int | None = None,
) -> dict[str, Any]:
    """Which PR/QRS/T region leads the exact regional Shapley game of each correct verdict.

    Under ``direction='positive'`` the leader has the strictly largest signed deletion drop;
    under ``direction='rule_out'`` (target-negative exams) the leader has the strictly most
    negative deletion drop (removing the normal region raises the class logit most). Exact
    top ties (including all-zero games) do not count as a leader, but remain in ``n_correct``
    so ``expected_leads_rate`` treats ties conservatively; ``n_ties`` and ``n_undefined`` are
    reported alongside. ``shapley_median_iqr`` always reports the original signed Shapley
    values. An exam is *strict* when all of its seeds (and all ``expected_n_seeds`` if
    specified) are defined, correct, and led by ``expected_region``.
    """
    if expected_region not in REGION_ORDER:
        raise ValueError(f"expected_region must be one of {REGION_ORDER}, got {expected_region!r}")
    if direction not in ("positive", "rule_out"):
        raise ValueError(f"direction must be 'positive' or 'rule_out', got {direction!r}")
    if expected_n_seeds is not None and expected_n_seeds < 1:
        raise ValueError(f"expected_n_seeds must be >= 1, got {expected_n_seeds}")
    sign = -1.0 if direction == "rule_out" else 1.0
    leader_counts = dict.fromkeys(REGION_ORDER, 0)
    per_exam: dict[str, list[bool]] = {}
    seen_exam_seeds: set[tuple[str, Any]] = set()
    correct_contribs: dict[str, list[float]] = {r: [] for r in REGION_ORDER}
    n_correct = 0
    n_ties = 0
    n_undefined = 0
    for rec in records:
        exam_key = str(rec["exam_id"])
        if "seed" in rec:
            pair = (exam_key, rec["seed"])
            if pair in seen_exam_seeds:
                raise ValueError(f"duplicate (exam_id, seed) record: {pair!r}")
            seen_exam_seeds.add(pair)
        correct = bool(rec["correct"])
        contributions = rec.get("contributions")
        defined = isinstance(contributions, Mapping) and all(
            r in contributions
            and isinstance(contributions[r], (int, float, np.integer, np.floating))
            and not isinstance(contributions[r], (bool, np.bool_))
            and math.isfinite(float(contributions[r]))
            for r in REGION_ORDER
        )
        if not defined:
            n_undefined += 1
        leader = _leader(contributions, sign=sign) if (correct and defined) else None
        per_exam.setdefault(exam_key, []).append(correct and defined and leader == expected_region)
        if not correct or not defined:
            continue
        n_correct += 1
        if leader is None:
            n_ties += 1
        else:
            leader_counts[leader] += 1
        assert isinstance(contributions, Mapping)
        for region in REGION_ORDER:
            correct_contribs[region].append(float(contributions[region]))
    expected_correct = leader_counts[expected_region]
    strict_exams = sum(
        bool(flags) and all(flags) and (expected_n_seeds is None or len(flags) == expected_n_seeds)
        for flags in per_exam.values()
    )
    return {
        "expected_region": expected_region,
        "direction": direction,
        "n_verdicts": len(records),
        "n_undefined": n_undefined,
        "n_correct": n_correct,
        "n_ties": n_ties,
        "expected_leads_correct": expected_correct,
        "expected_leads_rate": expected_correct / n_correct if n_correct else None,
        "leader_counts_correct": leader_counts,
        "n_exams": len(per_exam),
        "strict_all_seed_exams": strict_exams,
        "shapley_median_iqr": {r: median_iqr(v) for r, v in correct_contribs.items()},
    }
