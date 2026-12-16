"""Polarity-aware R-peak / QRS anchor detection.

Runs NeuroKit2's ``neurokit`` R-peak method (a bitwise copy in
:func:`_neurokit_peaks`) to provide:

- Independent attempts on the original ``y`` and the inverted ``-y`` signal.
- Validation of each attempt against ``min_count`` and ``hr_range_bpm``.
- Score-based selection between two valid attempts (peak count, HR
  plausibility, anchor amplitude; ties go to the positive polarity).

The detected indices reference the same sample positions in either polarity
because ``-y[k]`` and ``y[k]`` share index ``k``. The graph itself is always
built from the original ``y``; only the detection pre-step uses ``-y``.

Contract: ``graph_rpeak_polarity`` is ``+1`` when detection used
``y`` and ``-1`` when it used ``-y``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, NamedTuple

import numpy as np

from config.vocabulary import RPeakPolarityMode
from dataset.kernels import (
    RPEAK_HR_OUT_OF_RANGE,
    RPEAK_NON_MONOTONIC,
    RPEAK_OK,
    RPEAK_OUT_OF_BOUNDS,
    RPEAK_TOO_FEW_PEAKS,
    neurokit_peaks,
    rpeak_check,
)

_RPEAK_REASONS = {
    RPEAK_TOO_FEW_PEAKS: "rpeak_too_few_peaks",
    RPEAK_NON_MONOTONIC: "rpeak_non_monotonic",
    RPEAK_OUT_OF_BOUNDS: "rpeak_out_of_bounds",
    RPEAK_HR_OUT_OF_RANGE: "rpeak_hr_out_of_range",
}


@dataclass(frozen=True)
class RPeakResult:
    """Successful detection. ``polarity`` is ``+1`` or ``-1``."""

    peaks: np.ndarray
    polarity: int
    info: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RPeakFailure:
    """Detection failed for this lead. ``reason`` matches the canonical vocabulary."""

    reason: str
    details: dict[str, Any] = field(default_factory=dict)


_NK_SIZE_ERROR = (
    "NeuroKit error: signal_smooth(): 'size' should be between 1 and length of the signal."
)


def _neurokit_peaks(signal: np.ndarray, sampling_rate: int) -> tuple[np.ndarray, np.ndarray]:
    """R-peaks of ``signal`` and of ``-signal`` by NeuroKit2's ``neurokit`` method.

    Bitwise equal to ``nk.ecg_findpeaks(s, sampling_rate, method="neurokit")``
    for ``s = signal`` and ``s = -signal`` (neurokit2 0.2.13,
    ``_ecg_findpeaks_neurokit`` with its defaults).
    """
    from scipy.ndimage import uniform_filter1d

    sig = np.array(signal)
    absgrad = np.abs(np.gradient(sig))
    smooth_kernel = int(np.rint(0.1 * sampling_rate))
    avg_kernel = int(np.rint(0.75 * sampling_rate))
    for size in (smooth_kernel, avg_kernel):
        if size > len(sig) or size < 1:
            raise TypeError(_NK_SIZE_ERROR)
    smoothgrad = uniform_filter1d(absgrad, smooth_kernel, mode="nearest")
    avggrad = uniform_filter1d(smoothgrad, avg_kernel, mode="nearest")
    mindelay = int(np.rint(sampling_rate * 0.3))
    return neurokit_peaks(np.ascontiguousarray(sig), smoothgrad, avggrad, mindelay)


def _attempts(
    signal: np.ndarray, sampling_rate: int, polarities: tuple[int, ...]
) -> dict[int, np.ndarray | Exception]:
    try:
        pos, neg = _neurokit_peaks(signal, sampling_rate)
    except Exception as e:
        return dict.fromkeys(polarities, e)
    return {p: pos if p == 1 else neg for p in polarities}


def _check_attempt(
    attempt: np.ndarray | Exception,
    signal: np.ndarray,
    sampling_rate: int,
    min_count: int,
    hr_range_bpm: tuple[float, float],
) -> tuple[np.ndarray | None, str | None, dict[str, Any]]:
    info: dict[str, Any] = {
        "num_peaks_raw": 0,
        "hr_median_bpm": None,
        "median_anchor_amplitude": None,
    }
    if isinstance(attempt, Exception):
        return None, "rpeak_detection_exception", {**info, "exception": repr(attempt)}
    peaks = attempt
    info["num_peaks_raw"] = int(peaks.size)
    code, hr_median, anchor = rpeak_check(
        np.ascontiguousarray(peaks, dtype=np.int64),
        np.ascontiguousarray(signal),
        int(sampling_rate),
        int(min_count),
        float(hr_range_bpm[0]),
        float(hr_range_bpm[1]),
    )
    if code != RPEAK_OK:
        return peaks, _RPEAK_REASONS[code], info
    info["hr_median_bpm"] = float(hr_median)
    info["median_anchor_amplitude"] = float(anchor)
    return peaks, None, info


class _PolarityScore(NamedTuple):
    num_peaks: int
    heart_rate_closeness: float
    median_anchor_amplitude: float


def _score(info: dict[str, Any]) -> _PolarityScore:
    hr = info.get("hr_median_bpm")
    return _PolarityScore(
        num_peaks=int(info.get("num_peaks_raw") or 0),
        heart_rate_closeness=-abs(float(hr) - 70.0) if hr is not None else -1e9,
        median_anchor_amplitude=float(info.get("median_anchor_amplitude") or 0.0),
    )


def detect_rpeaks(
    signal: np.ndarray,
    sampling_rate: int,
    *,
    polarity_mode: RPeakPolarityMode = "auto",
    min_count: int = 3,
    hr_range_bpm: tuple[float, float] = (30.0, 240.0),
) -> RPeakResult | RPeakFailure:
    """Detect R-peaks with optional polarity-aware fallback.

    For ``polarity_mode='auto'``, both ``y`` and ``-y`` are always attempted
    (no early exit on the positive polarity); the better-scoring valid
    polarity is returned. If both fail, a single ``rpeak_no_valid_polarity``
    failure is returned with both per-polarity diagnostics in ``details``.
    """
    sig = np.asarray(signal).reshape(-1)
    if sig.size == 0:
        return RPeakFailure(
            reason="rpeak_too_few_peaks",
            details={"num_peaks_raw": 0, "signal_length": 0},
        )

    polarities = {"positive": (1,), "negative": (-1,)}.get(polarity_mode, (1, -1))
    attempts = _attempts(sig, sampling_rate, polarities)

    if polarity_mode == "positive":
        peaks, reason, info = _check_attempt(
            attempts[1], sig, sampling_rate, min_count, hr_range_bpm
        )
        if reason is not None:
            return RPeakFailure(reason=reason, details={"polarity": "positive", **info})
        return RPeakResult(
            peaks=peaks,
            polarity=1,
            info={"polarity": "positive", **info},
        )

    if polarity_mode == "negative":
        peaks, reason, info = _check_attempt(
            attempts[-1], -sig, sampling_rate, min_count, hr_range_bpm
        )
        if reason is not None:
            return RPeakFailure(reason=reason, details={"polarity": "negative", **info})
        return RPeakResult(
            peaks=peaks,
            polarity=-1,
            info={"polarity": "negative", **info},
        )

    pos_peaks, pos_reason, pos_info = _check_attempt(
        attempts[1], sig, sampling_rate, min_count, hr_range_bpm
    )
    neg_peaks, neg_reason, neg_info = _check_attempt(
        attempts[-1], -sig, sampling_rate, min_count, hr_range_bpm
    )
    pos_valid = pos_reason is None
    neg_valid = neg_reason is None

    if not pos_valid and not neg_valid:
        return RPeakFailure(
            reason="rpeak_no_valid_polarity",
            details={
                "positive_failure": pos_reason,
                "negative_failure": neg_reason,
                "positive_info": pos_info,
                "negative_info": neg_info,
            },
        )

    if pos_valid and not neg_valid:
        return RPeakResult(
            peaks=pos_peaks,
            polarity=1,
            info={"polarity": "positive", "negative_failure": neg_reason, **pos_info},
        )
    if neg_valid and not pos_valid:
        return RPeakResult(
            peaks=neg_peaks,
            polarity=-1,
            info={"polarity": "negative", "positive_failure": pos_reason, **neg_info},
        )

    pos_score = _score(pos_info)
    neg_score = _score(neg_info)
    if pos_score >= neg_score:
        return RPeakResult(
            peaks=pos_peaks,
            polarity=1,
            info={
                "polarity": "positive",
                "selected_score": list(pos_score),
                "alternate_score": list(neg_score),
                **pos_info,
            },
        )
    return RPeakResult(
        peaks=neg_peaks,
        polarity=-1,
        info={
            "polarity": "negative",
            "selected_score": list(neg_score),
            "alternate_score": list(pos_score),
            **neg_info,
        },
    )
