"""Visvalingam-Whyatt + PIP beat reduction and physiological anchor verification."""

from __future__ import annotations

import numpy as np
from numba import njit

MAX_GRAPH_NODES = int(np.iinfo(np.int16).max) + 1

_P_WIN_START_S, _P_WIN_END_S = 0.38, 0.08
_T_WIN_START_S, _T_WIN_END_S = 0.12, 0.50
_PIP_ZERO_ERR_EPS, _QUANT_MAX = 1e-12, 32767.0


@njit(cache=True)
def _tri_cost(y: np.ndarray, lo: int, i: int, hi: int, inv_fs: float, l2: bool) -> float:
    span = float(hi - lo)
    e_perp = abs(y[i] - (y[lo] + (y[hi] - y[lo]) * (float(i - lo) / span)))
    dt = span * inv_fs
    return np.sqrt(dt) * e_perp if l2 else 0.5 * dt * e_perp


# The heap order is written out in both loops: a shared helper made the reduction 3x slower.
@njit(cache=True)
def _heap_sift_up(keys: np.ndarray, nodes: np.ndarray, pos_of: np.ndarray, i: int) -> None:
    while i > 0:
        p = (i - 1) >> 1
        if not (keys[i] < keys[p] or (keys[i] == keys[p] and nodes[i] < nodes[p])):
            break
        keys[p], keys[i] = keys[i], keys[p]
        nodes[p], nodes[i] = nodes[i], nodes[p]
        pos_of[nodes[p]], pos_of[nodes[i]] = p, i
        i = p


@njit(cache=True)
def _heap_sift_down(
    keys: np.ndarray, nodes: np.ndarray, pos_of: np.ndarray, hsize: int, i: int
) -> None:
    while True:
        left = (i << 1) + 1
        if left >= hsize:
            break
        right = left + 1
        c = left
        if right < hsize and (
            keys[right] < keys[left] or (keys[right] == keys[left] and nodes[right] < nodes[left])
        ):
            c = right
        if not (keys[c] < keys[i] or (keys[c] == keys[i] and nodes[c] < nodes[i])):
            break
        keys[i], keys[c] = keys[c], keys[i]
        nodes[i], nodes[c] = nodes[c], nodes[i]
        pos_of[nodes[i]], pos_of[nodes[c]] = i, c
        i = c


@njit(cache=True)
def _window_peak_anchor(seg: np.ndarray, lo: int, hi: int, fallback: int) -> int:
    n = seg.size
    lo, hi = max(0, lo), min(n, hi)
    if hi <= lo:
        return fallback
    found, best_ext, best_ext_v = False, lo, -1.0
    best_k, best_v = lo, abs(seg[lo])
    for k in range(lo, hi):
        yk = seg[k]
        ak = abs(yk)
        if ak > best_v:
            best_k, best_v = k, ak
        if 0 < k < n - 1:
            yl, yr = seg[k - 1], seg[k + 1]
            is_ext = ((yk >= yl and yk >= yr) or (yk <= yl and yk <= yr)) and (yk != yl or yk != yr)
            if is_ext and (not found or ak > best_ext_v):
                found, best_ext, best_ext_v = True, k, ak
    return best_ext if found else best_k


@njit(cache=True)
def beat_anchors(seg: np.ndarray, r_loc: int, fs: int, protect_p_t: bool) -> np.ndarray:
    """Unsupervised physiological anchors: R, argmax, argmin, and optional P/T interior peaks."""
    out = np.empty(5 if protect_p_t else 3, np.int64)
    out[0], out[1], out[2] = r_loc, int(np.argmax(seg)), int(np.argmin(seg))
    if protect_p_t:
        out[3] = _window_peak_anchor(
            seg, r_loc - int(_P_WIN_START_S * fs), r_loc - int(_P_WIN_END_S * fs), r_loc
        )
        out[4] = _window_peak_anchor(
            seg, r_loc + int(_T_WIN_START_S * fs), r_loc + int(_T_WIN_END_S * fs), r_loc
        )
    return out


@njit(cache=True)
def _vw_select(
    y: np.ndarray, fs: float, k_budget: int, prot_idx: np.ndarray, l2: bool, max_gap: int
) -> np.ndarray:
    """Deterministic indexed-heap Visvalingam-Whyatt simplification (L1 area or L2 RMS)."""
    n = y.size
    eff_gap = max_gap if max_gap > 0 else n
    prot = np.zeros(n, np.bool_)
    prot[0] = prot[n - 1] = True
    for p in prot_idx:
        prot[p] = True

    prev_i, next_i = np.arange(-1, n - 1, dtype=np.int32), np.arange(1, n + 1, dtype=np.int32)
    next_i[n - 1] = -1
    alive = np.ones(n, np.bool_)
    keys, nodes, pos_of = np.empty(n, np.float64), np.empty(n, np.int32), np.full(n, -1, np.int32)
    hsize, inv_fs, n_prot = 0, 1.0 / fs, 0
    for i in range(n):
        if prot[i]:
            n_prot += 1
        else:
            keys[hsize] = _tri_cost(y, i - 1, i, i + 1, inv_fs, l2)
            nodes[hsize], pos_of[i] = i, hsize
            _heap_sift_up(keys, nodes, pos_of, hsize)
            hsize += 1

    target_k, rem = max(k_budget, n_prot), n
    while hsize > 0 and rem > target_k:
        i = nodes[0]
        hsize -= 1
        if hsize > 0:
            keys[0], nodes[0], pos_of[nodes[hsize]] = keys[hsize], nodes[hsize], 0
            _heap_sift_down(keys, nodes, pos_of, hsize, 0)
        pos_of[i] = -1
        lo, hi = prev_i[i], next_i[i]
        if (hi - lo) > eff_gap:
            continue
        alive[i] = False
        rem -= 1
        next_i[lo], prev_i[hi] = hi, lo
        for nb in (lo, hi):
            hp = pos_of[nb]
            if hp >= 0:
                new_k = _tri_cost(y, prev_i[nb], nb, next_i[nb], inv_fs, l2)
                old_k, keys[hp] = keys[hp], new_k
                if new_k < old_k:
                    _heap_sift_up(keys, nodes, pos_of, hp)
                else:
                    _heap_sift_down(keys, nodes, pos_of, hsize, hp)
    return np.flatnonzero(alive).astype(np.int64)


@njit(cache=True)
def _max_seg_error(y: np.ndarray, a: int, b: int) -> tuple[float, int]:
    if b - a <= 1:
        return -1.0, -1
    ya, slope, bd, bp = y[a], (y[b] - y[a]) / float(b - a), -1.0, -1
    for p in range(a + 1, b):
        d = abs(y[p] - (ya + slope * float(p - a)))
        if d > bd:
            bd, bp = d, p
    return bd, bp


@njit(cache=True)
def _pip_refine(y: np.ndarray, init_idx: np.ndarray, target_k: int) -> np.ndarray:
    """Insert greedy max-vertical-error (L-inf PIP) vertices until ``target_k`` nodes."""
    sel, m = np.empty(target_k, np.int64), init_idx.size
    sel[:m] = init_idx
    seg_d, seg_p = np.empty(target_k, np.float64), np.empty(target_k, np.int64)
    for s in range(m - 1):
        seg_d[s], seg_p[s] = _max_seg_error(y, sel[s], sel[s + 1])

    while m < target_k:
        best_s, best_d = -1, -1.0
        for s in range(m - 1):
            if seg_d[s] > best_d:
                best_d, best_s = seg_d[s], s
        if best_s < 0:
            break
        if best_d <= _PIP_ZERO_ERR_EPS:
            best_s, widest = -1, 1
            for s in range(m - 1):
                if sel[s + 1] - sel[s] > widest:
                    widest, best_s = sel[s + 1] - sel[s], s
            if best_s < 0:
                break
            p_new = (sel[best_s] + sel[best_s + 1]) // 2
        else:
            p_new = seg_p[best_s]
        for k in range(m, best_s + 1, -1):
            sel[k] = sel[k - 1]
            if k < m:
                seg_d[k], seg_p[k] = seg_d[k - 1], seg_p[k - 1]
        sel[best_s + 1] = p_new
        m += 1
        for s in (best_s, best_s + 1):
            seg_d[s], seg_p[s] = _max_seg_error(y, sel[s], sel[s + 1])
    return sel[:m].copy()


@njit(cache=True)
def select_beat_nodes(
    seg: np.ndarray,
    fs: int,
    target_k: int,
    pip_steps: int,
    r_loc: int,
    l2: bool,
    p_t: bool,
    gap: int,
) -> np.ndarray:
    """Select ``<= target_k`` beat nodes via Visvalingam-Whyatt + PIP refinement."""
    if seg.size <= target_k:
        return np.arange(seg.size, dtype=np.int64)
    y = seg.astype(np.float64)
    base = _vw_select(y, float(fs), target_k - pip_steps, beat_anchors(y, r_loc, fs, p_t), l2, gap)
    return base if (pip_steps <= 0 or base.size >= target_k) else _pip_refine(y, base, target_k)


@njit(cache=True)
def reduce_lead_beats(
    sig: np.ndarray,
    starts: np.ndarray,
    ends: np.ndarray,
    peaks: np.ndarray,
    fs: int,
    target_k: int,
    pip_steps: int,
    l2: bool,
    p_t: bool,
    gap: int,
    quant_scale: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Select and quantize all beats of one lead in a single compiled pass."""
    n_beats = starts.size
    counts = np.empty(n_beats, np.uint16)
    max_total = n_beats * target_k if gap <= 0 else int(np.sum(ends - starts + 1))
    t_out, y_out = np.empty(max_total, np.uint16), np.empty(max_total, np.int16)
    pos, q = 0, np.float64(quant_scale)
    for b in range(n_beats):
        s, e = starts[b], ends[b]
        seg = sig[s : e + 1]
        sel = select_beat_nodes(seg, fs, target_k, pip_steps, int(peaks[b] - s), l2, p_t, gap)
        if sel.size > MAX_GRAPH_NODES:
            raise ValueError("beat selection exceeded MAX_GRAPH_NODES")
        counts[b] = np.uint16(sel.size)
        for idx in sel:
            t_out[pos] = np.uint16(idx)
            y_out[pos] = np.int16(
                min(_QUANT_MAX, max(-_QUANT_MAX, np.rint(np.float64(seg[idx]) * q)))
            )
            pos += 1
    return counts, t_out[:pos].copy(), y_out[:pos].copy()


@njit(cache=True)
def verify_beat_anchors(
    t_u16: np.ndarray, g_ptr: np.ndarray, g_spans: np.ndarray, g_rlocs: np.ndarray
) -> int:
    """Return the first graph index missing start (0), end (span), or R-peak anchor, else -1."""
    for g in range(g_ptr.size - 1):
        lo, hi = g_ptr[g], g_ptr[g + 1]
        if hi - lo < 2 or int(t_u16[lo]) != 0 or int(t_u16[hi - 1]) != int(g_spans[g]):
            return g
        target = int(g_rlocs[g])
        pos = np.searchsorted(t_u16[lo:hi], target)
        if pos >= hi - lo or int(t_u16[lo + pos]) != target:
            return g
    return -1
