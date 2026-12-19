"""Global 3D-VCG R-peak detection and gapless beat-span partitioning."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numba import njit
from scipy.ndimage import uniform_filter1d

from dataset.beats import BoundaryType
from dataset.kernels import (
    BEAT_ANCHOR_OUT_OF_BOUNDS,
    BEAT_DURATION_OUT_OF_RANGE,
    BEAT_KEPT,
    BEAT_TOO_FEW_SAMPLES,
)

BEAT_SPAN_OVERFLOW = 7
MAX_COMPACT_BEAT_SPAN = 65535

_BOUNDARY_INTERIOR = int(BoundaryType.MIDDLE)
_BOUNDARY_FIRST = int(BoundaryType.FIRST)
_BOUNDARY_LAST = int(BoundaryType.LAST)
_BOUNDARY_ONLY_BEAT = int(BoundaryType.ONLY_BEAT)

# Standard 12-lead indices of the 8 independent leads: I, II, V1, V2, V3, V4, V5, V6.
_KORS_LEAD_INDICES = np.array([0, 1, 6, 7, 8, 9, 10, 11], dtype=np.int64)

# Kors regression matrix (Kors et al., 1990) mapping [I, II, V1..V6] -> [X, Y, Z].
_KORS_MATRIX = np.array(
    [
        [0.38, -0.07, -0.13, 0.05, -0.01, 0.14, 0.06, 0.54],
        [-0.07, 0.93, 0.06, -0.02, -0.05, 0.06, -0.17, 0.13],
        [0.11, -0.23, -0.43, -0.06, -0.14, -0.20, -0.11, 0.31],
    ],
    dtype=np.float64,
)


@dataclass(frozen=True)
class GlobalRPeakResult:
    """Global exam-level R-peak detection result."""

    peaks: np.ndarray
    median_hr_bpm: float
    used_kors_vcg: bool


@dataclass(frozen=True)
class GlobalRPeakFailure:
    """Recoverable exam-level R-peak detection failure."""

    reason: str
    details: dict[str, object]


def detect_global_vcg_peaks(
    signal: np.ndarray,
    graph_leads: Sequence[int],
    *,
    sampling_rate: int,
    min_count: int = 3,
    hr_range_bpm: tuple[float, float] = (30.0, 240.0),
    valid_lead_mask: np.ndarray | None = None,
) -> GlobalRPeakResult | GlobalRPeakFailure:
    """Detect polarity-free global R-peaks across an exam's leads."""
    if signal.ndim != 2:
        raise ValueError(f"signal must be [n_leads, n_samples], got shape {signal.shape}")
    n_leads, n_samples = signal.shape
    fs = int(sampling_rate)
    if fs <= 0:
        raise ValueError(f"sampling_rate must be positive, got {sampling_rate}")

    smooth_k = max(1, int(np.rint(0.10 * fs)))
    avg_k = max(1, int(np.rint(0.75 * fs)))
    if n_samples < max(avg_k, 10):
        return GlobalRPeakFailure(
            reason="rpeak_signal_too_short",
            details={"n_samples": int(n_samples), "min_samples": int(max(avg_k, 10))},
        )

    in_bounds = [int(lead) for lead in graph_leads if 0 <= int(lead) < n_leads]
    if not in_bounds:
        return GlobalRPeakFailure(
            reason="rpeak_no_valid_leads",
            details={"n_leads": int(n_leads)},
        )

    finite_all = np.all(np.isfinite(signal), axis=1)
    if valid_lead_mask is not None:
        if valid_lead_mask.shape != (n_leads,):
            raise ValueError(f"valid_lead_mask shape {valid_lead_mask.shape} != ({n_leads},)")
        finite_all = finite_all & np.asarray(valid_lead_mask, dtype=bool)
    finite_in_bounds = [lead for lead in in_bounds if bool(finite_all[lead])]
    if not finite_in_bounds:
        return GlobalRPeakFailure(
            reason="rpeak_non_finite_signal",
            details={"n_leads": int(n_leads)},
        )

    stds_in_bounds = np.array(
        [float(np.std(signal[lead].astype(np.float64))) for lead in finite_in_bounds],
        dtype=np.float64,
    )
    med_std = float(np.median(stds_in_bounds))
    if not np.isfinite(med_std) or med_std <= 0.0:
        return GlobalRPeakFailure(
            reason="rpeak_flat_signal",
            details={"median_std": float(med_std)},
        )

    sqi_ok = np.zeros(n_leads, dtype=bool)
    lo_std = 1e-3 * max(med_std, 1e-6)
    hi_std = 8.0 * max(med_std, 1e-6)
    for lead, std_val in zip(finite_in_bounds, stds_in_bounds.tolist(), strict=True):
        if lo_std < std_val < hi_std:
            sqi_ok[lead] = True

    if all(lead < n_leads for lead in _KORS_LEAD_INDICES.tolist()):
        active_kors = [
            lead
            for lead in _KORS_LEAD_INDICES.tolist()
            if sqi_ok[lead] and float(np.std(signal[lead].astype(np.float64))) >= 0.10 * med_std
        ]
        if len(active_kors) >= 4:
            d995_kors = np.array(
                [
                    float(np.percentile(np.abs(np.diff(signal[lead].astype(np.float64))), 99.5))
                    for lead in active_kors
                ],
                dtype=np.float64,
            )
            med_d995 = float(np.median(d995_kors))
            p75_d995 = float(np.percentile(d995_kors, 75))
            if np.isfinite(med_d995) and med_d995 > 0.0 and np.isfinite(p75_d995):
                flagged = [
                    lead
                    for lead, d_val in zip(active_kors, d995_kors.tolist(), strict=True)
                    if d_val > 5.0 * med_d995 and d_val > 2.5 * p75_d995
                ]
                if len(flagged) == 1:
                    sqi_ok[flagged[0]] = False

    use_kors = all(lead < n_leads for lead in _KORS_LEAD_INDICES.tolist()) and (
        int(np.sum(sqi_ok[_KORS_LEAD_INDICES])) >= 2
    )
    if use_kors:
        sig8 = np.zeros((8, n_samples), dtype=np.float64)
        for row_idx, lead in enumerate(_KORS_LEAD_INDICES.tolist()):
            if sqi_ok[lead]:
                sig8[row_idx] = signal[lead].astype(np.float64)
        vcg = _KORS_MATRIX @ sig8
    else:
        usable = [lead for lead in finite_in_bounds if sqi_ok[lead]]
        if not usable:
            usable = [
                lead
                for lead, std_val in zip(finite_in_bounds, stds_in_bounds.tolist(), strict=True)
                if std_val > 0.0
            ]
        if not usable:
            return GlobalRPeakFailure(
                reason="rpeak_flat_signal",
                details={"median_std": float(med_std)},
            )
        vcg = signal[usable].astype(np.float64)

    dvcg = np.gradient(vcg, axis=1)
    svel = np.sqrt(np.sum(dvcg * dvcg, axis=0))
    smag = np.sqrt(np.sum(vcg * vcg, axis=0))

    smoothgrad = uniform_filter1d(svel, smooth_k, mode="nearest")
    avggrad = uniform_filter1d(smoothgrad, avg_k, mode="nearest")
    mindelay = int(np.rint(0.24 * fs))

    above = smoothgrad > 1.5 * avggrad
    beg = np.flatnonzero(~above[:-1] & above[1:])
    end = np.flatnonzero(above[:-1] & ~above[1:])
    if (
        above[-1]
        and beg.size > 0
        and (end.size == 0 or int(beg[-1]) > int(end[-1]))
        and (n_samples - 1 - int(beg[-1])) <= int(np.rint(0.40 * fs))
    ):
        end = np.concatenate((end, np.array([n_samples - 1], dtype=np.int64)))
    if beg.size == 0 or end.size == 0:
        return GlobalRPeakFailure(
            reason="rpeak_too_few_peaks",
            details={"num_peaks": 0, "min_count": int(min_count)},
        )
    end = end[end > beg[0]]
    num_qrs = min(int(beg.size), int(end.size))
    if num_qrs == 0:
        return GlobalRPeakFailure(
            reason="rpeak_too_few_peaks",
            details={"num_peaks": 0, "min_count": int(min_count)},
        )
    beg = beg[:num_qrs]
    end = end[:num_qrs]
    min_len = float(np.median(end - beg)) * 0.4

    cand_peaks: list[int] = []
    cand_svel: list[float] = []
    cand_smag: list[float] = []
    for q in range(num_qrs):
        b_idx, e_idx = int(beg[q]), int(end[q])
        if (e_idx - b_idx) < min_len:
            continue
        peak = b_idx + int(np.argmax(smag[b_idx : e_idx + 1]))
        p_svel = float(np.max(svel[b_idx : e_idx + 1]))
        p_smag = float(smag[peak])
        if not cand_peaks or (peak - cand_peaks[-1]) > mindelay:
            cand_peaks.append(peak)
            cand_svel.append(p_svel)
            cand_smag.append(p_smag)
        elif p_smag > cand_smag[-1]:
            cand_peaks[-1] = peak
            cand_svel[-1] = p_svel
            cand_smag[-1] = p_smag

    peaks_list: list[int] = []
    if cand_peaks:
        ref_svel = float(np.percentile(cand_svel, 75))
        ref_smag = float(np.percentile(cand_smag, 75))
        t_wave_win = int(np.rint(0.50 * fs))
        kept_svel: list[float] = []
        kept_smag: list[float] = []
        for peak, p_svel, p_smag in zip(cand_peaks, cand_svel, cand_smag, strict=True):
            if p_svel < 0.16 * ref_svel and p_smag < 0.18 * ref_smag:
                continue
            if not peaks_list and peak <= t_wave_win and p_svel < 0.20 * ref_svel:
                continue
            if peaks_list and (peak - peaks_list[-1]) <= t_wave_win:
                prev_svel_ref = (
                    min(kept_svel[-1], 1.2 * ref_svel) if ref_svel > 0.0 else kept_svel[-1]
                )
                prev_smag_ref = (
                    min(kept_smag[-1], 1.2 * ref_smag) if ref_smag > 0.0 else kept_smag[-1]
                )
                if p_svel < 0.25 * prev_svel_ref:
                    continue
                if p_svel < 0.45 * prev_svel_ref and p_smag < 0.55 * prev_smag_ref:
                    continue
            peaks_list.append(peak)
            kept_svel.append(p_svel)
            kept_smag.append(p_smag)

    peaks = np.asarray(peaks_list, dtype=np.int64)
    if peaks.size < int(min_count):
        return GlobalRPeakFailure(
            reason="rpeak_too_few_peaks",
            details={"num_peaks": int(peaks.size), "min_count": int(min_count)},
        )

    rr_sec = np.diff(peaks).astype(np.float64) / float(fs)
    median_rr = float(np.median(rr_sec))
    if not np.isfinite(median_rr) or median_rr <= 0.0:
        return GlobalRPeakFailure(
            reason="rpeak_invalid_hr",
            details={"median_rr_sec": float(median_rr)},
        )
    median_hr = 60.0 / median_rr
    hr_lo, hr_hi = float(hr_range_bpm[0]), float(hr_range_bpm[1])
    if not (hr_lo <= median_hr <= hr_hi):
        return GlobalRPeakFailure(
            reason="rpeak_hr_out_of_range",
            details={
                "median_hr_bpm": float(median_hr),
                "hr_range_bpm": [hr_lo, hr_hi],
                "num_peaks": int(peaks.size),
            },
        )

    return GlobalRPeakResult(peaks=peaks, median_hr_bpm=median_hr, used_kors_vcg=use_kors)


def dominant_lead_polarity(
    lead_signal: np.ndarray,
    peaks: np.ndarray,
    sampling_rate: int,
) -> int:
    """Return ``+1`` or ``-1`` from the median signed peak amplitude within ±40 ms of R-peaks."""
    if peaks.size == 0:
        return 1
    half_win = max(1, int(np.rint(0.04 * sampling_rate)))
    n_samples = lead_signal.shape[0]
    signed_peaks = np.empty(peaks.size, dtype=np.float64)
    for i, rp in enumerate(peaks.tolist()):
        lo = max(0, rp - half_win)
        hi = min(n_samples, rp + half_win + 1)
        window = lead_signal[lo:hi]
        signed_peaks[i] = float(window[int(np.argmax(np.abs(window)))])
    return 1 if float(np.median(signed_peaks)) >= 0.0 else -1


@njit(cache=True)
def lead_non_flat_and_polarity(
    lead_signal: np.ndarray,
    starts: np.ndarray,
    ends: np.ndarray,
    peaks: np.ndarray,
    sampling_rate: int,
    min_valid_beats: int,
    min_amp: float,
) -> tuple[int, int]:
    """Count beats with float32 peak-to-peak > min_amp, then return dominant polarity if enough."""
    n_beats = starts.shape[0]
    non_flat = 0
    for b in range(n_beats):
        s_i = int(starts[b])
        e_i = int(ends[b])
        lo_v = lead_signal[s_i]
        hi_v = lo_v
        has_nan = lo_v != lo_v
        for k in range(s_i + 1, e_i + 1):
            v = lead_signal[k]
            if v != v:
                has_nan = True
                break
            if v < lo_v:
                lo_v = v
            elif v > hi_v:
                hi_v = v
        if not has_nan and float(np.float32(hi_v - lo_v)) > min_amp:
            non_flat += 1
    if non_flat < min_valid_beats:
        return non_flat, 0
    n_peaks = peaks.shape[0]
    if n_peaks == 0:
        return non_flat, 1
    half_win = max(1, int(np.rint(0.04 * sampling_rate)))
    n_samples = lead_signal.shape[0]
    signed_peaks = np.empty(n_peaks, dtype=np.float64)
    for i in range(n_peaks):
        rp = int(peaks[i])
        lo = rp - half_win if rp > half_win else 0
        hi = rp + half_win + 1
        if hi > n_samples:
            hi = n_samples
        best_val = lead_signal[lo]
        best_abs = abs(best_val)
        if best_val != best_val:
            return non_flat, -1
        for k in range(lo + 1, hi):
            v = lead_signal[k]
            if v != v:
                return non_flat, -1
            av = abs(v)
            if av > best_abs:
                best_abs = av
                best_val = v
        signed_peaks[i] = float(best_val)
    return non_flat, (1 if float(np.median(signed_peaks)) >= 0.0 else -1)


@njit(cache=True)
def global_beat_spans(
    peaks: np.ndarray,
    n_samples: int,
    sampling_rate: int,
    post_r_fraction: float,
    min_rr_sec: float,
    max_rr_sec: float,
    min_samples: int,
    skip_boundary_duration: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Partition ``[0, n_samples - 1]`` around global R-peaks with exact gapless boundaries."""
    n_beats = peaks.size
    starts = np.empty(n_beats, np.int64)
    ends = np.empty(n_beats, np.int64)
    boundary = np.empty(n_beats, np.int8)
    status = np.full(n_beats, BEAT_KEPT, np.int8)
    fs = np.float64(sampling_rate)

    for b in range(n_beats):
        rp = peaks[b]
        if n_beats == 1:
            starts[b] = 0
            ends[b] = n_samples - 1
            boundary[b] = np.int8(_BOUNDARY_ONLY_BEAT)
        elif b == 0:
            starts[b] = 0
            split = rp + int(np.rint(post_r_fraction * float(peaks[1] - rp)))
            if split <= rp:
                split = rp + 1
            if split > peaks[1]:
                split = peaks[1]
            ends[b] = split - 1
            boundary[b] = np.int8(_BOUNDARY_FIRST)
        elif b == n_beats - 1:
            prev_rp = peaks[b - 1]
            prev_split = prev_rp + int(np.rint(post_r_fraction * float(rp - prev_rp)))
            if prev_split <= prev_rp:
                prev_split = prev_rp + 1
            if prev_split > rp:
                prev_split = rp
            starts[b] = prev_split
            ends[b] = n_samples - 1
            boundary[b] = np.int8(_BOUNDARY_LAST)
        else:
            prev_rp = peaks[b - 1]
            prev_split = prev_rp + int(np.rint(post_r_fraction * float(rp - prev_rp)))
            if prev_split <= prev_rp:
                prev_split = prev_rp + 1
            if prev_split > rp:
                prev_split = rp
            next_rp = peaks[b + 1]
            next_split = rp + int(np.rint(post_r_fraction * float(next_rp - rp)))
            if next_split <= rp:
                next_split = rp + 1
            if next_split > next_rp:
                next_split = next_rp
            starts[b] = prev_split
            ends[b] = next_split - 1
            boundary[b] = np.int8(_BOUNDARY_INTERIOR)

        s = starts[b]
        e = ends[b]
        if s < 0 or e >= n_samples or rp < s or rp > e:
            status[b] = BEAT_ANCHOR_OUT_OF_BOUNDS
            continue
        n_seg = e - s + 1
        if n_seg < min_samples:
            status[b] = BEAT_TOO_FEW_SAMPLES
            continue
        if (e - s) > MAX_COMPACT_BEAT_SPAN:
            status[b] = BEAT_SPAN_OVERFLOW
            continue
        is_boundary = boundary[b] != np.int8(_BOUNDARY_INTERIOR)
        if not (skip_boundary_duration and is_boundary):
            dur = float(n_seg) / fs
            if dur < min_rr_sec or dur > max_rr_sec:
                status[b] = BEAT_DURATION_OUT_OF_RANGE
                continue

    return starts, ends, boundary, status
