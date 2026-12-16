"""Visvalingam-Whyatt + PIP beat reduction and physiological anchor verification."""

from __future__ import annotations

import numpy as np
from numba import njit

MAX_COMPACT_NODES_PER_GRAPH = int(np.iinfo(np.int16).max) + 1


@njit(cache=True)
def _tri_cost(y: np.ndarray, lo: int, i: int, hi: int, inv_fs: float, l2_mode: bool) -> float:
    span = float(hi - lo)
    frac = float(i - lo) / span
    e_perp = abs(y[i] - (y[lo] + (y[hi] - y[lo]) * frac))
    dt = span * inv_fs
    if l2_mode:
        return np.sqrt(dt) * e_perp
    return 0.5 * dt * e_perp


@njit(cache=True)
def _heap_sift_up(keys: np.ndarray, nodes: np.ndarray, pos_of: np.ndarray, hidx: int) -> None:
    while hidx > 0:
        parent = (hidx - 1) >> 1
        if keys[hidx] < keys[parent] or (
            keys[hidx] == keys[parent] and nodes[hidx] < nodes[parent]
        ):
            k_tmp = keys[parent]
            n_tmp = nodes[parent]
            keys[parent] = keys[hidx]
            nodes[parent] = nodes[hidx]
            keys[hidx] = k_tmp
            nodes[hidx] = n_tmp
            pos_of[nodes[parent]] = parent
            pos_of[nodes[hidx]] = hidx
            hidx = parent
        else:
            break


@njit(cache=True)
def _heap_sift_down(
    keys: np.ndarray, nodes: np.ndarray, pos_of: np.ndarray, hsize: int, hidx: int
) -> None:
    while True:
        left = (hidx << 1) + 1
        if left >= hsize:
            break
        right = left + 1
        smallest = left
        if right < hsize and (
            keys[right] < keys[left] or (keys[right] == keys[left] and nodes[right] < nodes[left])
        ):
            smallest = right
        if keys[smallest] < keys[hidx] or (
            keys[smallest] == keys[hidx] and nodes[smallest] < nodes[hidx]
        ):
            k_tmp = keys[hidx]
            n_tmp = nodes[hidx]
            keys[hidx] = keys[smallest]
            nodes[hidx] = nodes[smallest]
            keys[smallest] = k_tmp
            nodes[smallest] = n_tmp
            pos_of[nodes[hidx]] = hidx
            pos_of[nodes[smallest]] = smallest
            hidx = smallest
        else:
            break


@njit(cache=True)
def _window_peak_anchor(seg: np.ndarray, lo: int, hi: int, fallback: int) -> int:
    """Return the largest-``|y|`` interior local extremum in ``[lo, hi)``, else ``argmax(|y|)``."""
    n = seg.size
    if lo < 0:
        lo = 0
    if hi > n:
        hi = n
    if hi <= lo:
        return fallback
    int_lo = lo if lo > 1 else 1
    int_hi = hi if hi < n - 1 else n - 1
    found = False
    best_ext = lo
    best_ext_v = -1.0
    for k in range(int_lo, int_hi):
        yk = seg[k]
        yl = seg[k - 1]
        yr = seg[k + 1]
        if ((yk >= yl and yk >= yr) or (yk <= yl and yk <= yr)) and (yk != yl or yk != yr):
            v = abs(yk)
            if not found or v > best_ext_v:
                found = True
                best_ext_v = v
                best_ext = k
    if found:
        return best_ext
    best_k = lo
    best_v = abs(seg[lo])
    for k in range(lo + 1, hi):
        v = abs(seg[k])
        if v > best_v:
            best_v = v
            best_k = k
    return best_k


@njit(cache=True)
def prot5_anchors(seg: np.ndarray, r_loc: int, sampling_rate: int, protect_p_t: bool) -> np.ndarray:
    """Unsupervised physiological anchors: R, argmax, argmin, and optional P/T interior peaks.

    Pre-R (P-wave) searches ``[-380 ms, -80 ms]`` (covering prolonged 1dAVb PR intervals while
    staying clear of QRS onset) and post-R (T-wave) searches ``[+120 ms, +500 ms]`` (staying
    clear of wide RBBB/LBBB QRS tails), preferring true interior local extrema over window edges.
    """
    if not protect_p_t:
        out3 = np.empty(3, np.int64)
        out3[0] = r_loc
        out3[1] = int(np.argmax(seg))
        out3[2] = int(np.argmin(seg))
        return out3

    out = np.empty(5, np.int64)
    out[0] = r_loc
    out[1] = int(np.argmax(seg))
    out[2] = int(np.argmin(seg))
    out[3] = _window_peak_anchor(
        seg,
        r_loc - int(0.38 * sampling_rate),
        r_loc - int(0.08 * sampling_rate),
        r_loc,
    )
    out[4] = _window_peak_anchor(
        seg,
        r_loc + int(0.12 * sampling_rate),
        r_loc + int(0.50 * sampling_rate),
        r_loc,
    )
    return out


@njit(cache=True)
def vw_select_numba(
    y: np.ndarray,
    fs: float,
    k_budget: int,
    protected: np.ndarray,
    l2_mode: bool,
    max_gap: int,
) -> np.ndarray:
    """Deterministic indexed-heap Visvalingam-Whyatt simplification (L1 area or L2 RMS)."""
    n = y.size
    if n <= k_budget:
        return np.arange(n, dtype=np.int64)

    eff_max_gap = max_gap if max_gap > 0 else n
    prot = np.zeros(n, np.bool_)
    prot[0] = True
    prot[n - 1] = True
    for p_i in range(protected.size):
        p = protected[p_i]
        if 0 <= p < n:
            prot[p] = True

    prev_idx = np.empty(n, np.int32)
    next_idx = np.empty(n, np.int32)
    alive = np.ones(n, np.bool_)
    for i in range(n):
        prev_idx[i] = i - 1
        next_idx[i] = i + 1
    next_idx[n - 1] = -1

    keys = np.empty(n, np.float64)
    nodes = np.empty(n, np.int32)
    pos_of = np.full(n, -1, np.int32)
    hsize = 0
    inv_fs = 1.0 / fs
    n_prot = 0
    for i in range(n):
        if prot[i]:
            n_prot += 1
        elif 0 < i < n - 1:
            keys[hsize] = _tri_cost(y, i - 1, i, i + 1, inv_fs, l2_mode)
            nodes[hsize] = i
            pos_of[i] = hsize
            _heap_sift_up(keys, nodes, pos_of, hsize)
            hsize += 1

    target_k = k_budget if k_budget > n_prot else n_prot
    remaining = n

    while hsize > 0 and remaining > target_k:
        i = nodes[0]
        hsize -= 1
        if hsize > 0:
            keys[0] = keys[hsize]
            nodes[0] = nodes[hsize]
            pos_of[nodes[0]] = 0
            _heap_sift_down(keys, nodes, pos_of, hsize, 0)
        pos_of[i] = -1

        lo = prev_idx[i]
        hi = next_idx[i]
        if lo >= 0 and hi >= 0 and (hi - lo) > eff_max_gap:
            continue

        alive[i] = False
        remaining -= 1
        if lo >= 0:
            next_idx[lo] = hi
        if hi >= 0:
            prev_idx[hi] = lo

        if lo > 0 and pos_of[lo] >= 0:
            llo = prev_idx[lo]
            new_k = _tri_cost(y, llo, lo, hi, inv_fs, l2_mode) if (llo >= 0 and hi >= 0) else 1e30
            hp = pos_of[lo]
            old_k = keys[hp]
            keys[hp] = new_k
            if new_k < old_k:
                _heap_sift_up(keys, nodes, pos_of, hp)
            else:
                _heap_sift_down(keys, nodes, pos_of, hsize, hp)

        if 0 <= hi < n - 1 and pos_of[hi] >= 0:
            hhi = next_idx[hi]
            new_k = _tri_cost(y, lo, hi, hhi, inv_fs, l2_mode) if (lo >= 0 and hhi >= 0) else 1e30
            hp = pos_of[hi]
            old_k = keys[hp]
            keys[hp] = new_k
            if new_k < old_k:
                _heap_sift_up(keys, nodes, pos_of, hp)
            else:
                _heap_sift_down(keys, nodes, pos_of, hsize, hp)

    out = np.empty(remaining, np.int64)
    c = 0
    for i in range(n):
        if alive[i]:
            out[c] = i
            c += 1
    return out


@njit(cache=True)
def pip_refine_numba(y: np.ndarray, init_idx: np.ndarray, target_k: int) -> np.ndarray:
    """Insert greedy max-vertical-error (L-inf PIP) vertices until ``target_k`` nodes.

    When all chord errors are zero (e.g. a completely flat segment), deterministically
    bisects the widest remaining interval so the output remains strictly increasing.
    """
    n = y.size
    if n <= target_k:
        return np.arange(n, dtype=np.int64)
    if init_idx.size >= target_k:
        return init_idx.copy()

    sel = np.empty(target_k, np.int64)
    m = init_idx.size
    for i in range(m):
        sel[i] = init_idx[i]

    seg_dist = np.empty(target_k, np.float64)
    seg_pos = np.empty(target_k, np.int64)

    for s in range(m - 1):
        a = sel[s]
        b = sel[s + 1]
        if b - a <= 1:
            seg_dist[s] = -1.0
            seg_pos[s] = -1
        else:
            ya = y[a]
            slope = (y[b] - ya) / float(b - a)
            bd = -1.0
            bp = -1
            for p in range(a + 1, b):
                d = abs(y[p] - (ya + slope * float(p - a)))
                if d > bd:
                    bd = d
                    bp = p
            seg_dist[s] = bd
            seg_pos[s] = bp

    while m < target_k:
        best_s = -1
        best_d = -1.0
        for s in range(m - 1):
            if seg_dist[s] > best_d:
                best_d = seg_dist[s]
                best_s = s
        if best_s < 0:
            break
        if best_d <= 1e-12:
            widest_s = -1
            widest_gap = 1
            for s in range(m - 1):
                gap = sel[s + 1] - sel[s]
                if gap > widest_gap:
                    widest_gap = gap
                    widest_s = s
            if widest_s < 0:
                break
            best_s = widest_s
            p_new = (sel[widest_s] + sel[widest_s + 1]) // 2
        else:
            p_new = seg_pos[best_s]

        for k in range(m, best_s + 1, -1):
            sel[k] = sel[k - 1]
        sel[best_s + 1] = p_new
        for k in range(m - 1, best_s + 1, -1):
            seg_dist[k] = seg_dist[k - 1]
            seg_pos[k] = seg_pos[k - 1]
        m += 1

        for s in (best_s, best_s + 1):
            a = sel[s]
            b = sel[s + 1]
            if b - a <= 1:
                seg_dist[s] = -1.0
                seg_pos[s] = -1
            else:
                ya = y[a]
                slope = (y[b] - ya) / float(b - a)
                bd = -1.0
                bp = -1
                for p in range(a + 1, b):
                    d = abs(y[p] - (ya + slope * float(p - a)))
                    if d > bd:
                        bd = d
                        bp = p
                seg_dist[s] = bd
                seg_pos[s] = bp

    return sel[:m].copy()


@njit(cache=True)
def hybrid_vw_pip_numba(
    seg: np.ndarray,
    sampling_rate: int,
    target_nodes: int,
    pip_steps: int,
    r_loc: int,
    l2_mode: bool,
    protect_p_t: bool,
    max_gap: int,
) -> np.ndarray:
    """Select ``<= target_nodes`` beat nodes via Visvalingam-Whyatt + PIP refinement."""
    n = seg.size
    if n <= target_nodes:
        return np.arange(n, dtype=np.int64)
    y = seg.astype(np.float64)
    protected = prot5_anchors(y, r_loc, sampling_rate, protect_p_t)
    base_k = target_nodes - pip_steps
    if base_k < 5:
        base_k = 5
    base = vw_select_numba(y, float(sampling_rate), base_k, protected, l2_mode, max_gap)
    if pip_steps <= 0 or base.size >= target_nodes:
        return base
    return pip_refine_numba(y, base, target_nodes)


@njit(cache=True)
def lead_vw_pip_select(
    lead_signal: np.ndarray,
    starts: np.ndarray,
    ends: np.ndarray,
    peaks: np.ndarray,
    sampling_rate: int,
    target_nodes: int,
    pip_steps: int,
    l2_mode: bool,
    protect_p_t: bool,
    max_gap: int,
    quant_scale: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Select and quantize all beats of one lead in a single compiled pass.

    Returns ``(graph_n_nodes [B uint16], node_t_sample [N uint16], node_y_q [N int16])``.
    """
    n_beats = starts.size
    counts = np.empty(n_beats, np.uint16)
    max_total = 0
    for b in range(n_beats):
        seg_len = int(ends[b] - starts[b] + 1)
        min_cap = target_nodes if target_nodes >= 7 else 7
        cap_b = seg_len if seg_len < min_cap else min_cap
        if max_gap > 0 and seg_len > max_gap:
            cap_b = seg_len
        max_total += cap_b

    t_out = np.empty(max_total, np.uint16)
    y_out = np.empty(max_total, np.int16)
    pos = 0
    q_scale = np.float64(quant_scale)

    for b in range(n_beats):
        s = starts[b]
        e = ends[b]
        r_loc = int(peaks[b] - s)
        seg = lead_signal[s : e + 1]
        sel = hybrid_vw_pip_numba(
            seg, sampling_rate, target_nodes, pip_steps, r_loc, l2_mode, protect_p_t, max_gap
        )
        k_nodes = sel.size
        if k_nodes > MAX_COMPACT_NODES_PER_GRAPH:
            raise ValueError(
                "compact_nodes_v2 beat selection exceeded MAX_COMPACT_NODES_PER_GRAPH (32768)"
            )
        counts[b] = np.uint16(k_nodes)
        for k in range(k_nodes):
            idx = sel[k]
            t_out[pos] = np.uint16(idx)
            val = np.rint(np.float64(seg[idx]) * q_scale)
            if val > 32767.0:
                val = 32767.0
            elif val < -32767.0:
                val = -32767.0
            y_out[pos] = np.int16(val)
            pos += 1

    return counts, t_out[:pos].copy(), y_out[:pos].copy()


@njit(cache=True)
def verify_compact_anchors(
    t_u16: np.ndarray,
    graph_node_ptr: np.ndarray,
    graph_spans: np.ndarray,
    graph_r_locs: np.ndarray,
) -> int:
    """Return the first graph index missing start (0), end (span), or R-peak anchor, else -1."""
    n_graphs = graph_node_ptr.size - 1
    for g in range(n_graphs):
        lo = graph_node_ptr[g]
        hi = graph_node_ptr[g + 1]
        if hi - lo < 2:
            return g
        if int(t_u16[lo]) != 0 or int(t_u16[hi - 1]) != int(graph_spans[g]):
            return g
        target = int(graph_r_locs[g])
        left = lo
        right = hi - 1
        found = False
        while left <= right:
            mid = (left + right) >> 1
            val = int(t_u16[mid])
            if val == target:
                found = True
                break
            if val < target:
                left = mid + 1
            else:
                right = mid - 1
        if not found:
            return g
    return -1
