"""Global 3D-VCG R-peak detection and gapless beat-span partitioning."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numba import njit
from scipy.ndimage import uniform_filter1d

from lynx_ecg.data.beats import BoundaryType

BEAT_KEPT = 0
BEAT_TOO_FEW_SAMPLES = 1
BEAT_DURATION_OUT_OF_RANGE = 3
BEAT_ANCHOR_OUT_OF_BOUNDS = 5
BEAT_SPAN_OVERFLOW = 7
MAX_BEAT_SPAN = 65535
_B_MID, _B_FIRST, _B_LAST, _B_ONLY = (
    int(BoundaryType.MIDDLE),
    int(BoundaryType.FIRST),
    int(BoundaryType.LAST),
    int(BoundaryType.ONLY_BEAT),
)
_KORS_LEADS = (0, 1, 6, 7, 8, 9, 10, 11)
_KORS_MATRIX = np.array(
    [
        [0.38, -0.07, -0.13, 0.05, -0.01, 0.14, 0.06, 0.54],
        [-0.07, 0.93, 0.06, -0.02, -0.05, 0.06, -0.17, 0.13],
        [0.11, -0.23, -0.43, -0.06, -0.14, -0.20, -0.11, 0.31],
    ],
    dtype=np.float64,
)

# Leads whose standard deviation is far from the median lead are not used.
_SQI_FLOOR_STD = 1e-6
_SQI_MIN_RATIO = 1e-3
_SQI_MAX_RATIO = 8.0

# Among the Kors leads, a lead far noisier than the others is not used either.
_NOISY_STD_RATIO = 0.10
_NOISY_MIN_ACTIVE = 4
_NOISY_MED_RATIO = 5.0
_NOISY_P75_RATIO = 2.5
_KORS_MIN_LEADS = 2

# A QRS complex is where the smoothed velocity of the VCG exceeds its moving average.
_MIN_SIGNAL_SAMPLES = 10
_SMOOTH_WIN_S = 0.10
_AVG_WIN_S = 0.75
_QRS_THRESH_MULT = 1.5
_TAIL_QRS_MAX_S = 0.40
_MIN_QRS_LEN_RATIO = 0.4
_REFRACTORY_S = 0.24

# Peaks much weaker than the reference or the previous beat are noise or T waves.
_TWAVE_WIN_S = 0.50
_LOW_SV_RATIO = 0.16
_LOW_SM_RATIO = 0.18
_EARLY_SV_RATIO = 0.20
_TWAVE_REF_CAP = 1.2
_TWAVE_SV_HARD = 0.25
_TWAVE_SV_SOFT = 0.45
_TWAVE_SM_SOFT = 0.55

# Half of the window around the R peak that gives the polarity of a lead.
_POLARITY_HALF_WIN_S = 0.04


@dataclass(frozen=True)
class GlobalRPeakFailure:
    reason: str
    details: dict[str, object]


def _fail(reason: str, **details: object) -> GlobalRPeakFailure:
    return GlobalRPeakFailure(reason, details)


def _build_vcg(signal: np.ndarray, finite_leads: list[int]) -> np.ndarray | GlobalRPeakFailure:
    sig64 = signal.astype(np.float64, copy=False)
    n_leads = sig64.shape[0]
    stds = np.std(sig64[finite_leads], axis=1)
    med_std = float(np.median(stds))
    if not np.isfinite(med_std) or med_std <= 0.0:
        return _fail("rpeak_flat_signal", median_std=med_std)
    std_of = dict(zip(finite_leads, stds.tolist(), strict=True))
    base = max(med_std, _SQI_FLOOR_STD)
    sqi_ok = np.zeros(n_leads, dtype=bool)
    for lead, s in std_of.items():
        sqi_ok[lead] = _SQI_MIN_RATIO * base < s < _SQI_MAX_RATIO * base

    kors = list(_KORS_LEADS)
    has_kors = n_leads > max(_KORS_LEADS)
    if has_kors:
        active = [i for i in kors if sqi_ok[i] and std_of[i] >= _NOISY_STD_RATIO * med_std]
        if len(active) >= _NOISY_MIN_ACTIVE:
            d995 = np.percentile(np.abs(np.diff(sig64[active], axis=1)), 99.5, axis=1)
            med_d, p75_d = float(np.median(d995)), float(np.percentile(d995, 75))
            if np.isfinite(med_d) and med_d > 0.0 and np.isfinite(p75_d):
                hi_d = max(_NOISY_MED_RATIO * med_d, _NOISY_P75_RATIO * p75_d)
                flagged = [i for i, d in zip(active, d995.tolist(), strict=True) if d > hi_d]
                if len(flagged) == 1:
                    sqi_ok[flagged[0]] = False
    if has_kors and int(np.sum(sqi_ok[kors])) >= _KORS_MIN_LEADS:
        return _KORS_MATRIX @ np.where(sqi_ok[kors, None], sig64[kors], 0.0)
    usable = [i for i in finite_leads if sqi_ok[i]] or [i for i, s in std_of.items() if s > 0.0]
    return sig64[usable]


def _extract_peaks(svel: np.ndarray, smag: np.ndarray, fs: int) -> np.ndarray:
    smooth = uniform_filter1d(svel, max(1, int(np.rint(_SMOOTH_WIN_S * fs))), mode="nearest")
    avg = uniform_filter1d(smooth, max(1, int(np.rint(_AVG_WIN_S * fs))), mode="nearest")
    above = smooth > _QRS_THRESH_MULT * avg
    beg, end = np.flatnonzero(~above[:-1] & above[1:]), np.flatnonzero(above[:-1] & ~above[1:])
    tail_open = above[-1] and beg.size and (not end.size or int(beg[-1]) > int(end[-1]))
    if tail_open and (svel.size - 1 - int(beg[-1])) <= int(np.rint(_TAIL_QRS_MAX_S * fs)):
        end = np.append(end, np.int64(svel.size - 1))
    if not beg.size or not end.size:
        return np.empty(0, dtype=np.int64)
    end = end[end > beg[0]]
    n_qrs = min(int(beg.size), int(end.size))
    if not n_qrs:
        return np.empty(0, dtype=np.int64)
    beg, end = beg[:n_qrs], end[:n_qrs]
    min_len = float(np.median(end - beg)) * _MIN_QRS_LEN_RATIO
    mindelay = int(np.rint(_REFRACTORY_S * fs))
    cands: list[tuple[int, float, float]] = []
    for b, e in zip(beg.tolist(), end.tolist(), strict=True):
        if (e - b) < min_len:
            continue
        pk = b + int(np.argmax(smag[b : e + 1]))
        item = (pk, float(np.max(svel[b : e + 1])), float(smag[pk]))
        if not cands or (pk - cands[-1][0]) > mindelay:
            cands.append(item)
        elif item[2] > cands[-1][2]:
            cands[-1] = item
    if not cands:
        return np.empty(0, dtype=np.int64)

    ref_sv = float(np.percentile([c[1] for c in cands], 75))
    ref_sm = float(np.percentile([c[2] for c in cands], 75))
    t_win = int(np.rint(_TWAVE_WIN_S * fs))
    kept: list[tuple[int, float, float]] = []
    for pk, sv, sm in cands:
        if sv < _LOW_SV_RATIO * ref_sv and sm < _LOW_SM_RATIO * ref_sm:
            continue
        if not kept and pk <= t_win and sv < _EARLY_SV_RATIO * ref_sv:
            continue
        if kept and (pk - kept[-1][0]) <= t_win:
            psv = min(kept[-1][1], _TWAVE_REF_CAP * ref_sv) if ref_sv > 0.0 else kept[-1][1]
            psm = min(kept[-1][2], _TWAVE_REF_CAP * ref_sm) if ref_sm > 0.0 else kept[-1][2]
            if sv < _TWAVE_SV_HARD * psv or (
                sv < _TWAVE_SV_SOFT * psv and sm < _TWAVE_SM_SOFT * psm
            ):
                continue
        kept.append((pk, sv, sm))
    return np.array([c[0] for c in kept], dtype=np.int64)


def detect_global_vcg_peaks(
    signal: np.ndarray,
    graph_leads: Sequence[int],
    *,
    sampling_rate: int,
    min_count: int = 3,
    hr_range_bpm: tuple[float, float] = (30.0, 240.0),
    valid_lead_mask: np.ndarray | None = None,
) -> np.ndarray | GlobalRPeakFailure:
    """Detect polarity-free global R-peaks across an exam's leads."""
    if signal.ndim != 2 or sampling_rate <= 0:
        raise ValueError(f"invalid signal {signal.shape} or sampling_rate {sampling_rate}")
    n_leads, n_samples, fs = signal.shape[0], signal.shape[1], int(sampling_rate)
    min_s = max(max(1, int(np.rint(_AVG_WIN_S * fs))), _MIN_SIGNAL_SAMPLES)
    if n_samples < min_s:
        return _fail("rpeak_signal_too_short", n_samples=n_samples, min_samples=min_s)
    in_bounds = [int(i) for i in graph_leads if 0 <= int(i) < n_leads]
    if not in_bounds:
        return _fail("rpeak_no_valid_leads", n_leads=n_leads)
    finite = (
        np.all(np.isfinite(signal), axis=1)
        if valid_lead_mask is None
        else np.asarray(valid_lead_mask, bool)
    )
    finite_leads = [i for i in in_bounds if bool(finite[i])]
    if not finite_leads:
        return _fail("rpeak_non_finite_signal", n_leads=n_leads)
    vcg = _build_vcg(signal, finite_leads)
    if isinstance(vcg, GlobalRPeakFailure):
        return vcg
    dvcg = np.gradient(vcg, axis=1)
    svel = np.sqrt(np.sum(dvcg * dvcg, axis=0))
    smag = np.sqrt(np.sum(vcg * vcg, axis=0))
    peaks = _extract_peaks(svel, smag, fs)
    if peaks.size < min_count:
        return _fail("rpeak_too_few_peaks", num_peaks=int(peaks.size), min_count=min_count)
    median_hr = 60.0 / float(np.median(np.diff(peaks).astype(np.float64) / float(fs)))
    hr_lo, hr_hi = float(hr_range_bpm[0]), float(hr_range_bpm[1])
    if not (hr_lo <= median_hr <= hr_hi):
        return _fail(
            "rpeak_hr_out_of_range",
            median_hr_bpm=median_hr,
            hr_range_bpm=[hr_lo, hr_hi],
            num_peaks=int(peaks.size),
        )
    return peaks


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
    """Count non-flat beats in a finite lead and return its dominant R-peak polarity."""
    non_flat = 0
    for b in range(starts.shape[0]):
        s_i, e_i = int(starts[b]), int(ends[b])
        lo_v = hi_v = lead_signal[s_i]
        for k in range(s_i + 1, e_i + 1):
            v = lead_signal[k]
            if v < lo_v:
                lo_v = v
            elif v > hi_v:
                hi_v = v
        if float(np.float32(hi_v - lo_v)) > min_amp:
            non_flat += 1
    if non_flat < min_valid_beats:
        return non_flat, 0
    half_win = max(1, int(np.rint(_POLARITY_HALF_WIN_S * sampling_rate)))
    n_samples = lead_signal.shape[0]
    signed = np.empty(peaks.shape[0], dtype=np.float64)
    for i in range(peaks.shape[0]):
        rp = int(peaks[i])
        lo, hi = max(0, rp - half_win), min(n_samples, rp + half_win + 1)
        best_val, best_abs = lead_signal[lo], abs(lead_signal[lo])
        for k in range(lo + 1, hi):
            if abs(lead_signal[k]) > best_abs:
                best_val, best_abs = lead_signal[k], abs(lead_signal[k])
        signed[i] = float(best_val)
    return non_flat, (1 if float(np.median(signed)) >= 0.0 else -1)


@njit(cache=True)
def _beat_split(r0: int, r1: int, post_r_fraction: float) -> int:
    split = r0 + int(np.rint(post_r_fraction * float(r1 - r0)))
    return r0 + 1 if split <= r0 else (r1 if split > r1 else split)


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
    """Partition ``[0, n_samples - 1]`` around global R-peaks with gapless boundaries."""
    n_beats, fs = peaks.size, np.float64(sampling_rate)
    starts, ends = np.empty(n_beats, np.int64), np.empty(n_beats, np.int64)
    boundary, status = np.empty(n_beats, np.int8), np.full(n_beats, BEAT_KEPT, np.int8)
    for b in range(n_beats):
        rp = peaks[b]
        starts[b] = 0 if b == 0 else _beat_split(peaks[b - 1], rp, post_r_fraction)
        ends[b] = (
            n_samples - 1
            if b == n_beats - 1
            else _beat_split(rp, peaks[b + 1], post_r_fraction) - 1
        )
        bnd = (
            _B_ONLY
            if n_beats == 1
            else (_B_FIRST if b == 0 else (_B_LAST if b == n_beats - 1 else _B_MID))
        )
        boundary[b] = np.int8(bnd)
        s, e = starts[b], ends[b]
        if s < 0 or e >= n_samples or rp < s or rp > e:
            status[b] = BEAT_ANCHOR_OUT_OF_BOUNDS
        elif e - s + 1 < min_samples:
            status[b] = BEAT_TOO_FEW_SAMPLES
        elif (e - s) > MAX_BEAT_SPAN:
            status[b] = BEAT_SPAN_OVERFLOW
        elif not (skip_boundary_duration and bnd != _B_MID):
            dur = float(e - s + 1) / fs
            if dur < min_rr_sec or dur > max_rr_sec:
                status[b] = BEAT_DURATION_OUT_OF_RANGE
    return starts, ends, boundary, status
