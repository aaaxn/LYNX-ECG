"""Exact integer-arithmetic upper and dual Natural Visibility Graph builders."""

from __future__ import annotations

import numpy as np
from numba import njit

from lynx_ecg.data.kernels import FEATURE_AMPLITUDE, FEATURE_T_NORM_BEAT
from lynx_ecg.data.reduction import MAX_GRAPH_NODES

_DEBRUIJN_MUL = 0x077CB531
_BIT_POSITION = np.zeros(32, dtype=np.int16)
for _bit in range(20):
    _BIT_POSITION[((1 << _bit) * _DEBRUIJN_MUL & 0xFFFFFFFF) >> 27] = _bit
_BYTE_COUNTS = np.array([i.bit_count() for i in range(256)], dtype=np.int32)
_EMPTY_I64 = np.empty(0, dtype=np.int64)
_EMPTY_EDGES = np.empty((2, 0), dtype=np.int16)


@njit(cache=True)
def _nvg_scan(
    t_all: np.ndarray,
    y_all: np.ndarray,
    node_ptr: np.ndarray,
    edge_ptr: np.ndarray,
    edge_index_out: np.ndarray,
    lower: bool,
    write: bool,
) -> np.ndarray:
    n_graphs = node_ptr.size - 1
    counts = np.empty(0 if write else n_graphs, np.int32)
    for g in range(n_graphs):
        lo, n = node_ptr[g], node_ptr[g + 1] - node_ptr[g]
        pos, m = (edge_ptr[g] if write else 0), 0
        for i in range(n - 1):
            ti, yi = np.int64(t_all[lo + i]), np.int64(y_all[lo + i])
            max_dy = min_dy = np.int64(y_all[lo + i + 1]) - yi
            max_dt = min_dt = np.int64(t_all[lo + i + 1]) - ti
            for j in range(i + 1, n):
                hit = j == i + 1
                if not hit:
                    dy, dt = np.int64(y_all[lo + j]) - yi, np.int64(t_all[lo + j]) - ti
                    if dy * max_dt > max_dy * dt:
                        max_dy, max_dt, hit = dy, dt, True
                    elif lower and dy * min_dt < min_dy * dt:
                        min_dy, min_dt, hit = dy, dt, True
                if hit:
                    if write:
                        edge_index_out[0, pos], edge_index_out[1, pos] = np.int16(i), np.int16(j)
                        pos += 1
                    else:
                        m += 1
        if not write:
            counts[g] = m
    return counts


@njit(cache=True)
def _visibility_masks_20(t: np.ndarray, y: np.ndarray, lower: bool) -> np.ndarray:
    """Evaluate 32 independent 20-node graphs at a time using int32 cross-products."""
    n = len(t) // 20
    masks = np.empty((n, 19), np.int32)
    times, values = np.zeros((20, 32), np.int32), np.zeros((20, 32), np.int32)
    u_dy, l_dy = np.empty(32, np.int32), np.empty(32, np.int32)
    u_dt, l_dt, bits = np.empty(32, np.int32), np.empty(32, np.int32), np.empty(32, np.int32)
    for g in range(0, n, 32):
        lanes = min(32, n - g)
        for lane in range(lanes):
            for i in range(20):
                times[i, lane], values[i, lane] = t[(g + lane) * 20 + i], y[(g + lane) * 20 + i]
        for i in range(19):
            for lane in range(32):
                u_dt[lane] = l_dt[lane] = times[i + 1, lane] - times[i, lane]
                u_dy[lane] = l_dy[lane] = values[i + 1, lane] - values[i, lane]
                bits[lane] = 1 << (i + 1)
            for j in range(i + 2, 20):
                for lane in range(32):
                    dt = np.int32(times[j, lane] - times[i, lane])
                    dy = np.int32(values[j, lane] - values[i, lane])
                    up = np.int32(dy * u_dt[lane]) > np.int32(u_dy[lane] * dt)
                    down = lower & ~up & (np.int32(dy * l_dt[lane]) < np.int32(l_dy[lane] * dt))
                    u_dt[lane], u_dy[lane] = (dt, dy) if up else (u_dt[lane], u_dy[lane])
                    l_dt[lane], l_dy[lane] = (dt, dy) if down else (l_dt[lane], l_dy[lane])
                    bits[lane] |= int(up | down) << j
            for lane in range(lanes):
                masks[g + lane, i] = bits[lane]
    return masks


@njit(cache=True)
def _edges_from_masks(masks: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    counts, total = np.empty(len(masks), np.int32), 0
    for g in range(len(masks)):
        c = 0
        for i in range(19):
            m = masks[g, i]
            c += _BYTE_COUNTS[m & 255] + _BYTE_COUNTS[(m >> 8) & 255] + _BYTE_COUNTS[m >> 16]
        counts[g], total = c, total + c
    edges, pos = np.empty((2, total), np.int16), 0
    for g in range(len(masks)):
        for i in range(19):
            m = masks[g, i]
            while m:
                edges[0, pos] = i
                edges[1, pos] = _BIT_POSITION[(((m & -m) * _DEBRUIJN_MUL) & 0xFFFFFFFF) >> 27]
                pos += 1
                m &= m - 1
    return edges, counts


def _build_nvg(
    t_all: np.ndarray, y_all: np.ndarray, node_ptr: np.ndarray, *, lower: bool
) -> tuple[np.ndarray, np.ndarray]:
    if t_all.ndim != 1 or y_all.ndim != 1 or t_all.size != y_all.size:
        raise ValueError(f"t_all {t_all.shape} and y_all {y_all.shape} must be equal-length 1-D")
    bad_ptr = (
        node_ptr.ndim != 1
        or node_ptr.size < 1
        or int(node_ptr[0]) != 0
        or int(node_ptr[-1]) != t_all.size
    )
    if bad_ptr:
        raise ValueError(f"invalid node_ptr of shape {node_ptr.shape} for {t_all.size} nodes")
    node_counts = np.diff(node_ptr)
    if np.any(node_counts < 0) or np.any(node_counts > MAX_GRAPH_NODES):
        raise ValueError(f"graph node counts must lie in [0, {MAX_GRAPH_NODES}]")
    fast_20 = (
        t_all.dtype == np.uint16
        and y_all.dtype == np.int16
        and node_counts.size > 0
        and t_all.size == 20 * node_counts.size
        and bool(np.all(node_counts == 20))
        and int(t_all.max()) <= 32767
    )
    if fast_20:
        return _edges_from_masks(_visibility_masks_20(t_all, y_all, lower))
    counts = _nvg_scan(t_all, y_all, node_ptr, _EMPTY_I64, _EMPTY_EDGES, lower, False)
    edge_ptr = np.concatenate(([0], np.cumsum(counts, dtype=np.int64)))
    edge_index = np.empty((2, int(edge_ptr[-1])), dtype=np.int16)
    if edge_index.shape[1] > 0:
        _nvg_scan(t_all, y_all, node_ptr, edge_ptr, edge_index, lower, True)
    return edge_index, counts


def visibility_edge_counts(
    t_all: np.ndarray, y_all: np.ndarray, node_ptr: np.ndarray
) -> np.ndarray:
    """Count exact int64 time-space upper NVG edges for every graph in a batch."""
    return _nvg_scan(t_all, y_all, node_ptr, _EMPTY_I64, _EMPTY_EDGES, False, False)


def upper_visibility_edges(
    t_all: np.ndarray, y_all: np.ndarray, node_ptr: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(local_edge_index [2, E] int16, edge_counts [G] int32)`` for upper NVG."""
    return _build_nvg(t_all, y_all, node_ptr, lower=False)


def dual_visibility_edges(
    t_all: np.ndarray, y_all: np.ndarray, node_ptr: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(local_edge_index [2, E] int16, edge_counts [G] int32)`` for dual NVG."""
    return _build_nvg(t_all, y_all, node_ptr, lower=True)


@njit(cache=True)
def decode_node_features(
    t_u16: np.ndarray,
    y_i16: np.ndarray,
    node_ptr: np.ndarray,
    beat_span_samples: np.ndarray,
    sampling_rate: float,
    quant_scale: float,
    feature_codes: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Materialize ``(node_x [N, F] float32, node_t [N] float32)`` from quantized integer nodes."""
    n_nodes, n_graphs = t_u16.size, node_ptr.size - 1
    if y_i16.size != n_nodes or beat_span_samples.size != n_graphs:
        raise ValueError("input array length mismatch")
    node_x = np.empty((n_nodes, feature_codes.size), np.float32)
    node_t = np.empty(n_nodes, np.float32)
    inv_q, fs = np.float64(1.0) / np.float64(quant_scale), np.float64(sampling_rate)
    for g in range(n_graphs):
        lo, hi = node_ptr[g], node_ptr[g + 1]
        span_sec = np.float64(beat_span_samples[g]) / fs
        denom = np.float32(span_sec if span_sec > 1e-12 else 1.0)
        for idx in range(lo, hi):
            node_t[idx] = np.float32(np.float64(t_u16[idx]) / fs)
        for c in range(feature_codes.size):
            feat = feature_codes[c]
            if feat == FEATURE_AMPLITUDE:
                for idx in range(lo, hi):
                    node_x[idx, c] = np.float32(np.float64(y_i16[idx]) * inv_q)
            elif feat == FEATURE_T_NORM_BEAT:
                for idx in range(lo, hi):
                    node_x[idx, c] = node_t[idx] / denom
            else:
                for idx in range(lo, hi - 1):
                    node_x[idx, c] = node_t[idx + 1] - node_t[idx]
                if hi > lo:
                    node_x[hi - 1, c] = np.float32(0.0)
    return node_x, node_t
