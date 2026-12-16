"""Compiled per-beat kernels for the graph build.

Each kernel reproduces, operation for operation, the reference code named in
its docstring, so its output is bitwise equal: the same float64 or float32
operations in the same order, no fast-math, and the same tie rules.
"""

from __future__ import annotations

import numpy as np
from numba import njit

_NVG_ABS_TOL = 1e-14
_NVG_REL_TOL = 1e-14

BEAT_KEPT = 0
BEAT_TOO_FEW_SAMPLES = 1
BEAT_NAN_OR_INF = 2
BEAT_DURATION_OUT_OF_RANGE = 3
BEAT_FLAT_AMPLITUDE = 4
BEAT_ANCHOR_OUT_OF_BOUNDS = 5
BEAT_PIP_INVALID_OUTPUT = 6

FEATURE_AMPLITUDE = 0
FEATURE_T_NORM_BEAT = 1
FEATURE_DT_CONSECUTIVE = 2

BOUNDARY_MIDDLE = 0
BOUNDARY_FIRST = 1
BOUNDARY_LAST = 2
BOUNDARY_ONLY_BEAT = 3


@njit(cache=True)
def sosfilt_rows(sos: np.ndarray, x: np.ndarray, zi: np.ndarray) -> None:
    """Filter each row of ``x`` in place through second-order sections.

    Reference: scipy's ``_sosfilt`` kernel (``_sosfilt.pyx``). ``x`` is
    float64 ``[rows, n]``; ``zi`` is the float64 state ``[rows, sections, 2]``,
    also updated in place.
    """
    n_sections = sos.shape[0]
    for i in range(x.shape[0]):
        for n in range(x.shape[1]):
            x_cur = x[i, n]
            for s in range(n_sections):
                x_new = sos[s, 0] * x_cur + zi[i, s, 0]
                zi[i, s, 0] = sos[s, 1] * x_cur - sos[s, 4] * x_new + zi[i, s, 1]
                zi[i, s, 1] = sos[s, 2] * x_cur - sos[s, 5] * x_new
                x_cur = x_new
            x[i, n] = x_cur


@njit(cache=True)
def visibility_edges(ts: np.ndarray) -> np.ndarray:
    """Natural visibility graph edges as sorted unique ``src < dst`` pairs ``[2, E]``.

    Node ``k`` has the x-coordinate ``k``. Reference: ``ts2vg.NaturalVG`` 1.2.4
    (``_natural.pyx``, divide and conquer, no weights)
    followed by the sort and de-duplication of
    :func:`dataset.graph_ops.build_visibility_graph`.
    """
    n = ts.size
    cap = 4 * n + 16
    keys = np.empty(cap, np.int64)
    m = 0
    stack_left = np.empty(2 * n + 2, np.int64)
    stack_right = np.empty(2 * n + 2, np.int64)
    stack_left[0] = 0
    stack_right[0] = n
    top = 1
    while top > 0:
        top -= 1
        left = stack_left[top]
        right = stack_right[top]
        if left + 1 >= right:
            continue
        i = left
        val = ts[left]
        for k in range(left + 1, right):
            if ts[k] > val:
                val = ts[k]
                i = k
        x_a = np.float64(i)
        y_a = ts[i]
        horizon = -np.inf
        for d in range(1, i - left + 1):
            x_b = np.float64(i - d)
            y_b = ts[i - d]
            slope = (y_b - y_a) / (-(x_b - x_a))
            tol = max(_NVG_ABS_TOL, _NVG_REL_TOL * max(abs(x_a), abs(x_b), abs(y_a), abs(y_b)))
            if (slope - horizon) > tol:
                if m == cap:
                    cap *= 2
                    grown = np.empty(cap, np.int64)
                    grown[:m] = keys[:m]
                    keys = grown
                keys[m] = (i - d) * 4294967296 + i
                m += 1
                horizon = slope
        horizon = -np.inf
        for d in range(1, right - i):
            x_b = np.float64(i + d)
            y_b = ts[i + d]
            slope = (y_b - y_a) / (x_b - x_a)
            tol = max(_NVG_ABS_TOL, _NVG_REL_TOL * max(abs(x_a), abs(x_b), abs(y_a), abs(y_b)))
            if (slope - horizon) > tol:
                if m == cap:
                    cap *= 2
                    grown = np.empty(cap, np.int64)
                    grown[:m] = keys[:m]
                    keys = grown
                keys[m] = i * 4294967296 + (i + d)
                m += 1
                horizon = slope
        stack_left[top] = left
        stack_right[top] = i
        stack_left[top + 1] = i + 1
        stack_right[top + 1] = right
        top += 2
    sorted_keys = np.sort(keys[:m])
    out = np.empty((2, m), np.int64)
    e = 0
    for k in range(m):
        if k > 0 and sorted_keys[k] == sorted_keys[k - 1]:
            continue
        src = sorted_keys[k] // 4294967296
        dst = sorted_keys[k] % 4294967296
        if src < dst:
            out[0, e] = src
            out[1, e] = dst
            e += 1
    return out[:, :e].copy()


@njit(cache=True)
def turning_points(y_filt: np.ndarray, r_peak_local_idx: int, max_gap_samples: int) -> np.ndarray:
    """Sorted local indices of the turning points of one filtered beat.

    ``max_gap_samples < 0`` means no gap filling and no forced endpoints.
    ``y_filt`` is float64.
    """
    n = y_filt.size
    selected = np.zeros(max(n, 1), np.bool_)
    if n < 3:
        if n > 0:
            selected[0] = True
            selected[n - 1] = True
            if 0 <= r_peak_local_idx < n:
                selected[r_peak_local_idx] = True
        return np.flatnonzero(selected[:n]).astype(np.int64)

    dy = np.empty(n - 1, np.float64)
    for k in range(n - 1):
        dy[k] = y_filt[k + 1] - y_filt[k]
    for k in range(n - 2):
        if dy[k] * dy[k + 1] < 0:
            selected[k + 1] = True
    dy_sign = np.sign(dy)
    last = 0.0
    seen = False
    for k in range(n - 1):
        if dy_sign[k] != 0:
            last = dy_sign[k]
            seen = True
        elif seen:
            dy_sign[k] = last
    for k in range(n - 2):
        if dy_sign[k] * dy_sign[k + 1] < 0:
            selected[k + 1] = True

    if 0 <= r_peak_local_idx < n:
        selected[r_peak_local_idx] = True

    count = 0
    for k in range(n):
        if selected[k]:
            count += 1
    if count < 2:
        selected[np.argmax(y_filt)] = True
        selected[np.argmin(y_filt)] = True
        count = 0
        for k in range(n):
            if selected[k]:
                count += 1
    if count < 2:
        if not selected[0]:
            selected[0] = True
        else:
            selected[n - 1] = True

    if max_gap_samples >= 0:
        selected[0] = True
        selected[n - 1] = True
        base = np.flatnonzero(selected)
        for k in range(base.size - 1):
            lo = base[k]
            gap = base[k + 1] - lo
            if gap > max_gap_samples:
                n_inserts = (gap - 1) // max_gap_samples
                step = gap / (n_inserts + 1)
                for j in range(1, n_inserts + 1):
                    selected[int(np.rint(lo + j * step))] = True
    return np.flatnonzero(selected).astype(np.int64)


@njit(cache=True)
def qrs_peaks(
    signal: np.ndarray,
    beg_qrs: np.ndarray,
    end_qrs: np.ndarray,
    min_len: float,
    mindelay: int,
    sign: float,
) -> np.ndarray:
    """R-peaks inside the QRS windows, for ``signal`` (sign 1) or ``-signal`` (sign -1).

    Reference: the loop of ``neurokit2.ecg.ecg_findpeaks._ecg_findpeaks_neurokit``
    0.2.13 with ``scipy.signal.find_peaks(data, prominence=(None, None))``
    (``_local_maxima_1d`` and ``_peak_prominences`` with no window).
    ``signal`` is the float32 lead; the windows are pairs ``beg_qrs[i], end_qrs[i]``.
    """
    num_qrs = min(beg_qrs.size, end_qrs.size)
    peaks = np.empty(num_qrs + 1, np.int64)
    peaks[0] = 0
    n_peaks = 1
    for q in range(num_qrs):
        beg = beg_qrs[q]
        end = end_qrs[q]
        if (end - beg) < min_len:
            continue
        length = end - beg
        x = np.empty(max(length, 0), np.float64)
        for k in range(length):
            x[k] = np.float64(np.float32(sign) * signal[beg + k])
        best_peak = -1
        best_prominence = -np.inf
        i = 1
        i_max = length - 1
        while i < i_max:
            if x[i - 1] < x[i]:
                i_ahead = i + 1
                while i_ahead < i_max and x[i_ahead] == x[i]:
                    i_ahead += 1
                if x[i_ahead] < x[i]:
                    peak = (i + i_ahead - 1) // 2
                    left_min = x[peak]
                    j = peak
                    while j >= 0 and x[j] <= x[peak]:
                        if x[j] < left_min:
                            left_min = x[j]
                        j -= 1
                    right_min = x[peak]
                    j = peak
                    while j <= length - 1 and x[j] <= x[peak]:
                        if x[j] < right_min:
                            right_min = x[j]
                        j += 1
                    prominence = x[peak] - max(left_min, right_min)
                    if best_peak < 0 or prominence > best_prominence:
                        best_prominence = prominence
                        best_peak = peak
                    i = i_ahead
            i += 1
        if best_peak >= 0:
            peak_at = beg + best_peak
            if peak_at - peaks[n_peaks - 1] > mindelay:
                peaks[n_peaks] = peak_at
                n_peaks += 1
    return peaks[1:n_peaks].copy()


@njit(cache=True)
def neurokit_peaks(signal: np.ndarray, smoothgrad: np.ndarray, avggrad: np.ndarray, mindelay: int):
    """R-peaks of ``signal`` and of ``-signal`` from the smoothed absolute gradient.

    Reference: ``_ecg_findpeaks_neurokit`` (neurokit2 0.2.13) after its two
    ``signal_smooth`` calls: threshold ``1.5 * avggrad`` in the dtype of
    ``avggrad``, QRS windows from the threshold crossings, ``min_len`` as 0.4
    times the mean window length, then :func:`qrs_peaks` for each polarity.
    """
    n = smoothgrad.size
    beg = np.empty(n, np.int64)
    end = np.empty(n, np.int64)
    n_beg = 0
    n_end = 0
    factor = avggrad.dtype.type(1.5)
    for k in range(n - 1):
        now = smoothgrad[k] > factor * avggrad[k]
        nxt = smoothgrad[k + 1] > factor * avggrad[k + 1]
        if not now and nxt:
            beg[n_beg] = k
            n_beg += 1
        elif now and not nxt:
            end[n_end] = k
            n_end += 1
    if n_beg == 0:
        empty = np.empty(0, np.int64)
        return empty, empty
    first = beg[0]
    kept_end = np.empty(n_end, np.int64)
    n_kept = 0
    for k in range(n_end):
        if end[k] > first:
            kept_end[n_kept] = end[k]
            n_kept += 1
    num_qrs = min(n_beg, n_kept)
    total = 0
    for k in range(num_qrs):
        total += kept_end[k] - beg[k]
    min_len = (np.float64(total) / num_qrs) * 0.4 if num_qrs > 0 else np.nan
    beg_qrs = beg[:n_beg]
    end_qrs = kept_end[:n_kept]
    return (
        qrs_peaks(signal, beg_qrs, end_qrs, min_len, mindelay, 1.0),
        qrs_peaks(signal, beg_qrs, end_qrs, min_len, mindelay, -1.0),
    )


RPEAK_OK = 0
RPEAK_TOO_FEW_PEAKS = 1
RPEAK_NON_MONOTONIC = 2
RPEAK_OUT_OF_BOUNDS = 3
RPEAK_HR_OUT_OF_RANGE = 4


@njit(cache=True)
def rpeak_check(
    peaks: np.ndarray,
    signal: np.ndarray,
    sampling_rate: int,
    min_count: int,
    hr_lo: float,
    hr_hi: float,
):
    """Validate detected R-peaks and return ``(code, hr_median_bpm, median_anchor_amplitude)``.

    The rules run in this order: at least ``min_count`` peaks, strictly
    increasing, all inside the signal, and a median heart rate
    ``60 / median(rr)`` inside ``[hr_lo, hr_hi]``. The info is
    ``60 / np.median(rr)`` in float64 and
    ``np.median(np.abs(signal[peaks]))``, whose mean of the two middle values
    runs in the dtype of ``signal``. The two numbers are NaN unless the code is
    ``RPEAK_OK``.
    """
    m = peaks.size
    if m < min_count:
        return RPEAK_TOO_FEW_PEAKS, np.nan, np.nan
    for k in range(m - 1):
        if not peaks[k + 1] - peaks[k] > 0:
            return RPEAK_NON_MONOTONIC, np.nan, np.nan
    lo = peaks[0]
    hi = peaks[0]
    for k in range(m):
        lo = min(lo, peaks[k])
        hi = max(hi, peaks[k])
    if lo < 0 or hi >= signal.size:
        return RPEAK_OUT_OF_BOUNDS, np.nan, np.nan
    rr = np.empty(m - 1, np.float64)
    for k in range(m - 1):
        rr[k] = np.float64(peaks[k + 1] - peaks[k]) / np.float64(sampling_rate)
    rr.sort()
    half = (m - 1) // 2
    rr_median = rr[half] if (m - 1) % 2 == 1 else (rr[half - 1] + rr[half]) / 2.0
    if rr_median <= 0:
        return RPEAK_HR_OUT_OF_RANGE, np.nan, np.nan
    hr = 60.0 / rr_median
    if hr < hr_lo or hr > hr_hi:
        return RPEAK_HR_OUT_OF_RANGE, np.nan, np.nan
    amp = np.empty(m, signal.dtype)
    for k in range(m):
        amp[k] = abs(signal[peaks[k]])
    amp.sort()
    half = m // 2
    if m % 2 == 1:
        anchor = amp[half]
    else:
        two = amp.dtype.type(2.0)
        anchor = amp.dtype.type(amp[half - 1] + amp[half]) / two
    return RPEAK_OK, hr, np.float64(anchor)


@njit(cache=True)
def beat_spans(
    signal: np.ndarray,
    peaks: np.ndarray,
    sampling_rate: int,
    rr_lo: float,
    rr_hi: float,
    min_amplitude: float,
    min_samples: int,
    skip_duration_for_boundary: bool,
):
    """Beat spans of one lead and the beat-level QC verdict of each.

    The spans follow the midpoint rule: a beat starts at the midpoint between
    its R-peak and the previous one (sample 0 for the first beat) and ends one
    sample before the next midpoint (the last sample for the last beat). The
    checks run in this order: too few samples, NaN or inf, duration out of
    range, flat amplitude, anchor out of bounds. ``status[b]`` is ``BEAT_KEPT``
    or the code of the first failed check. With ``skip_duration_for_boundary``,
    a boundary beat skips the duration check: its span starts or ends at an edge
    of the recording, so its duration is not a cardiac cycle.
    """
    n_samples = signal.size
    n_beats = peaks.size
    starts = np.empty(n_beats, np.int64)
    ends = np.empty(n_beats, np.int64)
    boundary = np.empty(n_beats, np.int8)
    status = np.zeros(n_beats, np.int8)
    fs = np.float64(sampling_rate)
    for b in range(n_beats):
        peak = peaks[b]
        if n_beats == 1:
            start = 0
            end = n_samples - 1
            bt = BOUNDARY_ONLY_BEAT
        else:
            start = 0 if b == 0 else (peaks[b - 1] + peak) // 2
            end = n_samples - 1 if b == n_beats - 1 else (peak + peaks[b + 1]) // 2 - 1
            if b == 0:
                bt = BOUNDARY_FIRST
            elif b == n_beats - 1:
                bt = BOUNDARY_LAST
            else:
                bt = BOUNDARY_MIDDLE
        starts[b] = start
        ends[b] = end
        boundary[b] = bt
        n_seg = end - start + 1
        if n_seg < min_samples:
            status[b] = BEAT_TOO_FEW_SAMPLES
            continue
        finite = True
        for k in range(start, end + 1):
            if not np.isfinite(signal[k]):
                finite = False
                break
        if not finite:
            status[b] = BEAT_NAN_OR_INF
            continue
        duration = n_seg / fs
        skip_duration = bt != BOUNDARY_MIDDLE and skip_duration_for_boundary
        if not skip_duration and (duration < rr_lo or duration > rr_hi):
            status[b] = BEAT_DURATION_OUT_OF_RANGE
            continue
        seg_max = signal[start]
        seg_min = signal[start]
        for k in range(start + 1, end + 1):
            v = signal[k]
            if v > seg_max:
                seg_max = v
            if v < seg_min:
                seg_min = v
        if np.float64(seg_max) - np.float64(seg_min) <= min_amplitude:
            status[b] = BEAT_FLAT_AMPLITUDE
            continue
        if not (start <= peak <= end):
            status[b] = BEAT_ANCHOR_OUT_OF_BOUNDS
    return starts, ends, boundary, status


@njit(cache=True)
def lead_turning_points(
    filtered: np.ndarray,
    starts: np.ndarray,
    ends: np.ndarray,
    peaks: np.ndarray,
    status: np.ndarray,
    max_gap_samples: int,
):
    n_beats = starts.size
    ptr = np.zeros(n_beats + 1, np.int64)
    out = np.empty(max(filtered.size, 1), np.int64)
    m = 0
    for b in range(n_beats):
        if status[b] == BEAT_KEPT:
            seg = filtered[starts[b] : ends[b] + 1].astype(np.float64)
            selected = turning_points(seg, peaks[b] - starts[b], max_gap_samples)
            if m + selected.size > out.size:
                grown = np.empty(2 * (m + selected.size), np.int64)
                grown[:m] = out[:m]
                out = grown
            out[m : m + selected.size] = selected
            m += selected.size
        ptr[b + 1] = m
    return out[:m].copy(), ptr


@njit(cache=True)
def fill_node_features(
    out: np.ndarray,
    amplitude: np.ndarray,
    node_t: np.ndarray,
    beat_duration_sec: float,
    features: np.ndarray,
) -> None:
    """Write the node features of one beat into ``out`` ``[n_nodes, len(features)]``.

    ``features`` holds ``FEATURE_*`` codes. ``beat_duration_sec`` is the full
    first-to-last-sample span of the beat; ``t_norm_beat`` divides each node
    time by it (by 1 when it is at most 1e-12).
    """
    k_nodes = node_t.size
    denom = np.float32(beat_duration_sec if beat_duration_sec > 1e-12 else 1.0)
    for c in range(features.size):
        feature = features[c]
        for k in range(k_nodes):
            if feature == FEATURE_AMPLITUDE:
                out[k, c] = amplitude[k]
            elif feature == FEATURE_T_NORM_BEAT:
                out[k, c] = node_t[k] / denom
            elif k < k_nodes - 1:
                out[k, c] = node_t[k + 1] - node_t[k]
            else:
                out[k, c] = np.float32(0.0)


@njit(cache=True)
def beat_graphs(
    signal: np.ndarray,
    amplitude_source: np.ndarray,
    starts: np.ndarray,
    ends: np.ndarray,
    status: np.ndarray,
    selected: np.ndarray,
    selected_ptr: np.ndarray,
    expected_count: np.ndarray,
    anchors: np.ndarray,
    sampling_rate: int,
    features: np.ndarray,
):
    """Check each kept beat's selection and build its node features and edges.

    A selection passes with at least 2 indices, strictly increasing, all
    inside the beat, the exact count when ``expected_count[b] >= 0``, and each
    in-range anchor of ``anchors[b]`` (required local indices, padded with -1).
    A failed check sets ``status[b]`` to ``BEAT_PIP_INVALID_OUTPUT`` (in
    place). Node and edge arrays hold the kept beats only, concatenated in
    beat order.
    """
    n_beats = starts.size
    node_counts = np.zeros(n_beats, np.int64)
    edge_counts = np.zeros(n_beats, np.int64)
    n_features = features.size
    cap_nodes = max(selected.size, 1)
    node_x = np.empty((cap_nodes, n_features), np.float32)
    node_t = np.empty(cap_nodes, np.float32)
    node_original = np.empty(cap_nodes, np.int64)
    edge_cap = 4 * cap_nodes + 16
    edges = np.empty((2, edge_cap), np.int64)
    n_nodes = 0
    n_edges = 0
    fs = np.float64(sampling_rate)

    for b in range(n_beats):
        if status[b] != BEAT_KEPT:
            continue
        start = starts[b]
        end = ends[b]
        n_seg = end - start + 1
        sel = selected[selected_ptr[b] : selected_ptr[b + 1]]
        k_nodes = sel.size
        valid = k_nodes >= 2
        if valid:
            for k in range(1, k_nodes):
                if sel[k] <= sel[k - 1]:
                    valid = False
            if sel[0] < 0 or sel[k_nodes - 1] >= n_seg:
                valid = False
            if expected_count[b] >= 0 and k_nodes != expected_count[b]:
                valid = False
            for a in range(anchors.shape[1]):
                anchor = anchors[b, a]
                if 0 <= anchor < n_seg:
                    found = False
                    for k in range(k_nodes):
                        if sel[k] == anchor:
                            found = True
                    if not found:
                        valid = False
        if not valid:
            status[b] = BEAT_PIP_INVALID_OUTPUT
            continue

        amplitude = np.empty(k_nodes, np.float32)
        t = np.empty(k_nodes, np.float32)
        for k in range(k_nodes):
            amplitude[k] = amplitude_source[start + sel[k]]
            t[k] = np.float32(np.float64(sel[k]) / fs)
        fill_node_features(
            node_x[n_nodes : n_nodes + k_nodes], amplitude, t, (end - start) / fs, features
        )
        for k in range(k_nodes):
            node_t[n_nodes + k] = t[k]
            node_original[n_nodes + k] = sel[k] + start
        node_counts[b] = k_nodes
        n_nodes += k_nodes

        beat_edges = visibility_edges(amplitude.astype(np.float64))
        e = beat_edges.shape[1]
        if n_edges + e > edge_cap:
            edge_cap = 2 * (n_edges + e)
            grown = np.empty((2, edge_cap), np.int64)
            grown[:, :n_edges] = edges[:, :n_edges]
            edges = grown
        edges[:, n_edges : n_edges + e] = beat_edges
        edge_counts[b] = e
        n_edges += e

    return (
        node_counts,
        edge_counts,
        node_x[:n_nodes].copy(),
        node_t[:n_nodes].copy(),
        node_original[:n_nodes].copy(),
        edges[:, :n_edges].copy(),
    )
