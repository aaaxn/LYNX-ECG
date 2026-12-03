"""Per-beat node-reduction algorithms.

All reducers return ``np.ndarray[int64]`` containing **local** indices into
the input beat (0..n-1), sorted and unique. Local indices are translated
to exam-absolute samples by the writer using ``graph_start_sample[g]``.

Methods:

- :func:`reduce_none`. Keep every sample.
- :func:`reduce_uniform`. ``round(linspace(0, n-1, K))``. Endpoints preserved
  by construction. Does **not** preserve R-peak.
- :func:`reduce_median_pool`. K bins via :func:`numpy.array_split`. First bin
  index forced to 0, last bin index forced to n-1. Middle bins pick the real
  sample whose amplitude is closest to the bin's amplitude median. Does
  **not** preserve R-peak.
- :func:`reduce_pip_anchored`. Perceptually Important Points with anchored
  ``[start, r_peak, end]``. Distance is computed in normalized
  ``(x_norm, y_norm)`` space (only for selection); returned indices reference
  real samples.
- :func:`reduce_turning_points`. Local extrema of a lowpass-filtered signal.

These are the raw selection algorithms. Method dispatch, config wiring, the
lead-level pre-pass, and per-beat QC live in :mod:`dataset.reduction` (the
:class:`~dataset.reduction.BeatReducer` strategies).
"""

from __future__ import annotations

import heapq
from itertools import pairwise

import numpy as np

_FLAT_EPS = 1e-12


def reduce_none(y: np.ndarray) -> np.ndarray:
    """Keep all samples. Returns ``arange(n)``."""
    n = int(np.asarray(y).shape[0])
    return np.arange(n, dtype=np.int64)


def reduce_uniform(y: np.ndarray, target_nodes: int) -> np.ndarray:
    """``round(linspace(0, n-1, K))`` with endpoints kept."""
    if target_nodes <= 0:
        raise ValueError(f"target_nodes must be > 0, got {target_nodes}")
    n = int(np.asarray(y).shape[0])
    if n <= target_nodes:
        return np.arange(n, dtype=np.int64)
    raw = np.linspace(0.0, float(n - 1), target_nodes)
    idx = np.round(raw).astype(np.int64)
    return np.unique(idx)


def reduce_median_pool(y: np.ndarray, target_nodes: int) -> np.ndarray:
    """K equal-ish bins via :func:`numpy.array_split` over ``arange(n)``.

    Bin 0 forces index 0, bin K-1 forces index n-1; middle bins pick the
    real sample whose amplitude is closest to the bin's amplitude median.
    """
    if target_nodes <= 0:
        raise ValueError(f"target_nodes must be > 0, got {target_nodes}")
    y_arr = np.asarray(y)
    n = int(y_arr.shape[0])
    if n <= target_nodes:
        return np.arange(n, dtype=np.int64)

    bins = np.array_split(np.arange(n, dtype=np.int64), target_nodes)
    selected = np.empty(target_nodes, dtype=np.int64)
    last = target_nodes - 1
    for i, bin_idx in enumerate(bins):
        if i == 0:
            selected[i] = 0
        elif i == last:
            selected[i] = n - 1
        else:
            bin_y = y_arr[bin_idx]
            med = np.median(bin_y)
            local = int(np.argmin(np.abs(bin_y - med)))
            selected[i] = int(bin_idx[local])
    return np.unique(selected)


def _best_pip_candidate(
    *,
    si: int,
    sj: int,
    x_norm: np.ndarray,
    y_norm: np.ndarray,
) -> tuple[float, int] | None:
    """Return the best PIP candidate inside ``(si, sj)``.

    Points are scored by perpendicular distance to the segment joining the
    selected endpoints, and ties inside the segment keep the lowest index via
    ``np.argmax``.
    """
    if sj - si < 2:
        return None

    x1 = x_norm[si]
    y1 = y_norm[si]
    x2 = x_norm[sj]
    y2 = y_norm[sj]
    dx = x2 - x1
    dy = y2 - y1
    denom = float(np.hypot(dx, dy))
    if denom < _FLAT_EPS:
        return None

    mid = np.arange(si + 1, sj, dtype=np.int64)
    xs = x_norm[mid]
    ys = y_norm[mid]
    num = np.abs(dx * (y1 - ys) - (x1 - xs) * dy)
    distances = num / denom
    j = int(np.argmax(distances))
    return float(distances[j]), int(mid[j])


def reduce_pip_anchored(
    y: np.ndarray,
    target_nodes: int,
    r_peak_local_idx: int | None,
    *,
    normalize_distance_axes: bool = True,
) -> np.ndarray:
    """Perceptually Important Points with anchored ``[start, r_peak, end]``.

    Distance is perpendicular distance from each non-selected point to the
    line segment defined by its two neighbouring selected points, computed
    in normalized ``(x_norm, y_norm)`` space when
    ``normalize_distance_axes=True``.

    Anchor handling:

    - Always preserves ``start`` (index 0) and ``end`` (index n-1).
    - Preserves ``r_peak`` if ``r_peak_local_idx`` is given and falls strictly
      inside ``[0, n-1]``. If it coincides with start or end, anchors collapse
      and only 2 unique anchors remain.
    - If ``target_nodes <= unique_anchors``, returns the unique anchors
      (the algorithm cannot honour both "preserve anchors" and "K nodes").

    If ``n <= target_nodes``, returns ``arange(n)`` (all samples).

    Returned indices reference real samples in the input beat. The
    normalization is used only for distance computation; nothing in the
    return value is normalized.
    """
    if target_nodes <= 0:
        raise ValueError(f"target_nodes must be > 0, got {target_nodes}")
    y_arr = np.asarray(y)
    n = int(y_arr.shape[0])
    if n <= target_nodes:
        return np.arange(n, dtype=np.int64)

    anchors: set[int] = {0, n - 1}
    if r_peak_local_idx is not None and 0 <= int(r_peak_local_idx) < n:
        anchors.add(int(r_peak_local_idx))

    if len(anchors) >= target_nodes:
        return np.array(sorted(anchors), dtype=np.int64)

    if normalize_distance_axes:
        x_norm = np.arange(n, dtype=np.float64) / float(n - 1)
        y64 = y_arr.astype(np.float64, copy=False)
        y_min = float(y64.min())
        y_max = float(y64.max())
        y_range = y_max - y_min
        y_norm = np.zeros(n, dtype=np.float64) if y_range < _FLAT_EPS else (y64 - y_min) / y_range
    else:
        x_norm = np.arange(n, dtype=np.float64)
        y_norm = y_arr.astype(np.float64, copy=False)

    selected: set[int] = set(anchors)
    heap: list[tuple[float, int, int, int]] = []

    def push_segment(si: int, sj: int) -> None:
        candidate = _best_pip_candidate(si=si, sj=sj, x_norm=x_norm, y_norm=y_norm)
        if candidate is None:
            return
        distance, idx = candidate
        heapq.heappush(heap, (-distance, si, idx, sj))

    sel_sorted = sorted(selected)
    for k in range(len(sel_sorted) - 1):
        push_segment(sel_sorted[k], sel_sorted[k + 1])

    while len(selected) < target_nodes and heap:
        _, si, best_idx, sj = heapq.heappop(heap)
        if best_idx in selected:
            continue
        selected.add(best_idx)
        push_segment(si, best_idx)
        push_segment(best_idx, sj)

    return np.array(sorted(selected), dtype=np.int64)


def _fill_gaps(selected: set[int], max_gap: int) -> None:
    sorted_idx = sorted(selected)
    for lo, hi in pairwise(sorted_idx):
        gap = hi - lo
        if gap > max_gap:
            n_inserts = (gap - 1) // max_gap
            step = gap / (n_inserts + 1)
            for j in range(1, n_inserts + 1):
                selected.add(round(lo + j * step))


def reduce_turning_points(
    y_filtered: np.ndarray,
    r_peak_local_idx: int,
    *,
    max_gap_samples: int | None = None,
) -> np.ndarray:
    """Select turning points (local extrema) from the filtered signal.

    Returns local indices into the beat (same contract as all other reducers).
    The R-peak is force-injected if not naturally a turning point.

    When *max_gap_samples* is ``None`` (default), endpoints are NOT forced.
    When set, endpoints **are** forced and any consecutive gap larger than the
    threshold is filled with uniformly-spaced nodes.
    """
    y_filt = np.asarray(y_filtered, dtype=np.float64).ravel()
    n = len(y_filt)

    if n < 3:
        return np.array(sorted({0, n - 1, int(r_peak_local_idx)} & set(range(n))), dtype=np.int64)

    dy = np.diff(y_filt)

    sign_changes = dy[:-1] * dy[1:] < 0
    tp_indices = np.where(sign_changes)[0] + 1

    dy_sign = np.sign(dy)
    nz = np.nonzero(dy_sign)[0]
    if nz.size > 0:
        last_nz_idx = np.full(len(dy_sign), -1, dtype=np.intp)
        last_nz_idx[nz] = nz
        np.maximum.accumulate(last_nz_idx, out=last_nz_idx)
        fill_mask = last_nz_idx >= 0
        dy_sign[fill_mask] = dy_sign[last_nz_idx[fill_mask]]
    flat_changes = dy_sign[:-1] * dy_sign[1:] < 0
    flat_tp = np.where(flat_changes)[0] + 1

    selected = set(tp_indices.tolist()) | set(flat_tp.tolist())

    r_idx = int(r_peak_local_idx)
    if 0 <= r_idx < n:
        selected.add(r_idx)

    if len(selected) < 2:
        selected.add(int(np.argmax(y_filt)))
        selected.add(int(np.argmin(y_filt)))
    if len(selected) < 2:
        candidates = {0, n - 1} - selected
        if candidates:
            selected.add(candidates.pop())
        elif 0 not in selected:
            selected.add(0)
        else:
            selected.add(n - 1)

    if max_gap_samples is not None:
        selected.add(0)
        selected.add(n - 1)
        _fill_gaps(selected, max_gap_samples)

    return np.array(sorted(selected), dtype=np.int64)
