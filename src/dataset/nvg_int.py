"""Exact integer-arithmetic upper and dual Natural Visibility Graph builders."""

from __future__ import annotations

import numpy as np
from numba import njit

from dataset.kernels import FEATURE_AMPLITUDE, FEATURE_T_NORM_BEAT
from dataset.vw_pip import MAX_COMPACT_NODES_PER_GRAPH


@njit(cache=True)
def nvg_time_int_count_batch(
    t_all: np.ndarray,
    y_all: np.ndarray,
    node_ptr: np.ndarray,
) -> np.ndarray:
    """Count exact int64 time-space upper NVG edges for every graph in a batch."""
    n_total = t_all.size
    if y_all.size != n_total:
        raise ValueError("t_all and y_all length mismatch")
    n_graphs = node_ptr.size - 1
    counts = np.empty(n_graphs, np.int32)
    for g in range(n_graphs):
        lo = node_ptr[g]
        hi = node_ptr[g + 1]
        if lo < 0 or hi < lo or hi > n_total:
            raise ValueError("node_ptr out of bounds")
        n = hi - lo
        if n > MAX_COMPACT_NODES_PER_GRAPH:
            raise ValueError("graph node count exceeds int16 endpoint limit")
        if n <= 1:
            counts[g] = 0
            continue
        m = 0
        for i in range(n - 1):
            ti = np.int64(t_all[lo + i])
            yi = np.int64(y_all[lo + i])
            best_dy = np.int64(y_all[lo + i + 1]) - yi
            best_dt = np.int64(t_all[lo + i + 1]) - ti
            m += 1
            for j in range(i + 2, n):
                dy = np.int64(y_all[lo + j]) - yi
                dt = np.int64(t_all[lo + j]) - ti
                if dy * best_dt > best_dy * dt:
                    m += 1
                    best_dy = dy
                    best_dt = dt
        counts[g] = m
    return counts


@njit(cache=True)
def nvg_time_int_fill_local_batch(
    t_all: np.ndarray,
    y_all: np.ndarray,
    node_ptr: np.ndarray,
    edge_ptr: np.ndarray,
    edge_index_out: np.ndarray,
) -> None:
    """Fill subgraph-local ``int16 [2, E]`` ``edge_index`` (``src < dst``) for a batch."""
    n_total = t_all.size
    if y_all.size != n_total:
        raise ValueError("t_all and y_all length mismatch")
    if edge_ptr.size != node_ptr.size:
        raise ValueError("edge_ptr and node_ptr length mismatch")
    if edge_index_out.ndim != 2 or edge_index_out.shape[0] != 2:
        raise ValueError("edge_index_out must have shape [2, E]")
    out_cap = edge_index_out.shape[1]
    n_graphs = node_ptr.size - 1
    for g in range(n_graphs):
        lo = node_ptr[g]
        hi = node_ptr[g + 1]
        if lo < 0 or hi < lo or hi > n_total:
            raise ValueError("node_ptr out of bounds")
        pos = edge_ptr[g]
        end_pos = edge_ptr[g + 1]
        if pos < 0 or end_pos < pos or end_pos > out_cap:
            raise ValueError("edge_ptr out of bounds")
        n = hi - lo
        if n > MAX_COMPACT_NODES_PER_GRAPH:
            raise ValueError("graph node count exceeds int16 endpoint limit")
        if n <= 1:
            if pos != end_pos:
                raise ValueError("edge_ptr count mismatch for graph with <= 1 node")
            continue
        for i in range(n - 1):
            ti = np.int64(t_all[lo + i])
            yi = np.int64(y_all[lo + i])
            best_dy = np.int64(y_all[lo + i + 1]) - yi
            best_dt = np.int64(t_all[lo + i + 1]) - ti
            if pos >= end_pos:
                raise ValueError("edge_ptr capacity overflow")
            edge_index_out[0, pos] = np.int16(i)
            edge_index_out[1, pos] = np.int16(i + 1)
            pos += 1
            for j in range(i + 2, n):
                dy = np.int64(y_all[lo + j]) - yi
                dt = np.int64(t_all[lo + j]) - ti
                if dy * best_dt > best_dy * dt:
                    if pos >= end_pos:
                        raise ValueError("edge_ptr capacity overflow")
                    edge_index_out[0, pos] = np.int16(i)
                    edge_index_out[1, pos] = np.int16(j)
                    pos += 1
                    best_dy = dy
                    best_dt = dt
        if pos != end_pos:
            raise ValueError("edge_ptr end mismatch")


@njit(cache=True)
def _visibility_masks_20(t: np.ndarray, y: np.ndarray, dual: bool) -> np.ndarray:
    """Evaluate each candidate across 32 independent graphs, in destination order.

    The caller bounds both products by 65535 * 32767. Keeping the lane
    dimension fixed lets LLVM vectorize comparisons and conditional updates.
    """
    n = len(t) // 20
    masks = np.empty((n, 19), np.int32)
    times = np.zeros((20, 32), np.int32)
    values = np.zeros_like(times)
    upper_dy = np.empty(32, np.int32)
    lower_dy = np.empty_like(upper_dy)
    upper_dt = np.empty_like(upper_dy)
    lower_dt = np.empty_like(upper_dy)
    bits = np.empty_like(upper_dy)
    for g in range(0, n, 32):
        for lane in range(min(32, n - g)):
            for i in range(20):
                times[i, lane] = t[(g + lane) * 20 + i]
                values[i, lane] = y[(g + lane) * 20 + i]
        for i in range(19):
            for lane in range(32):
                upper_dt[lane] = lower_dt[lane] = times[i + 1, lane] - times[i, lane]
                upper_dy[lane] = lower_dy[lane] = values[i + 1, lane] - values[i, lane]
                bits[lane] = 1 << (i + 1)
            for j in range(i + 2, 20):
                for lane in range(32):
                    dt = np.int32(times[j, lane] - times[i, lane])
                    dy = np.int32(values[j, lane] - values[i, lane])
                    up = np.int32(dy * upper_dt[lane]) > np.int32(upper_dy[lane] * dt)
                    down = (
                        dual & ~up & (np.int32(dy * lower_dt[lane]) < np.int32(lower_dy[lane] * dt))
                    )
                    upper_dt[lane] = dt if up else upper_dt[lane]
                    upper_dy[lane] = dy if up else upper_dy[lane]
                    lower_dt[lane] = dt if down else lower_dt[lane]
                    lower_dy[lane] = dy if down else lower_dy[lane]
                    bits[lane] |= int(up | down) << j
            for lane in range(min(32, n - g)):
                masks[g + lane, i] = bits[lane]
    return masks


_BIT_POSITION = np.zeros(32, dtype=np.int16)
for _bit in range(20):
    _BIT_POSITION[((1 << _bit) * 0x077CB531 & 0xFFFFFFFF) >> 27] = _bit
_BYTE_COUNTS = np.array([i.bit_count() for i in range(256)], dtype=np.int32)


@njit(cache=True)
def _edges_from_masks(masks: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Size the output exactly, then emit each row's set bits from low to high."""
    counts = np.empty(len(masks), np.int32)
    total = 0
    for g in range(len(masks)):
        count = 0
        for i in range(19):
            mask = masks[g, i]
            count += (
                _BYTE_COUNTS[mask & 255]
                + _BYTE_COUNTS[(mask >> 8) & 255]
                + _BYTE_COUNTS[mask >> 16]
            )
        counts[g] = count
        total += count
    edges = np.empty((2, total), np.int16)
    pos = 0
    for g in range(len(masks)):
        for i in range(19):
            mask = masks[g, i]
            while mask:
                key = (((mask & -mask) * 0x077CB531) & 0xFFFFFFFF) >> 27
                edges[0, pos] = i
                edges[1, pos] = _BIT_POSITION[key]
                pos += 1
                mask &= mask - 1
    return edges, counts


def _can_vectorize_20(t: np.ndarray, y: np.ndarray, node_counts: np.ndarray) -> bool:
    """Otherwise use the general int64 kernels, including for long time spans."""
    return (
        t.dtype == np.uint16
        and y.dtype == np.int16
        and node_counts.size > 0
        and t.size == 20 * node_counts.size
        and np.all(node_counts == 20)
        and int(t.max()) <= 32767
    )


def build_nvg_time_int_batch(
    t_all: np.ndarray,
    y_all: np.ndarray,
    node_ptr: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(local_edge_index [2, E] int16, edge_counts [G] int32)`` for a batch."""
    if t_all.ndim != 1 or y_all.ndim != 1 or t_all.size != y_all.size:
        raise ValueError(
            f"t_all ({t_all.shape}) and y_all ({y_all.shape}) must be 1-D arrays of equal length"
        )
    if node_ptr.ndim != 1 or node_ptr.size < 1:
        raise ValueError(f"node_ptr must be a non-empty 1-D array, got shape {node_ptr.shape}")
    if int(node_ptr[0]) != 0 or int(node_ptr[-1]) != t_all.size:
        raise ValueError(
            f"node_ptr endpoints [{int(node_ptr[0])}, {int(node_ptr[-1])}] do not span {t_all.size} nodes"
        )
    node_counts = np.diff(node_ptr)
    if np.any(node_counts < 0) or np.any(node_counts > MAX_COMPACT_NODES_PER_GRAPH):
        raise ValueError(f"node_ptr graph counts must lie in [0, {MAX_COMPACT_NODES_PER_GRAPH}]")
    if _can_vectorize_20(t_all, y_all, node_counts):
        return _edges_from_masks(_visibility_masks_20(t_all, y_all, False))
    counts = nvg_time_int_count_batch(t_all, y_all, node_ptr)
    edge_ptr = np.empty(counts.size + 1, dtype=np.int64)
    edge_ptr[0] = 0
    np.cumsum(counts, dtype=np.int64, out=edge_ptr[1:])
    total_edges = int(edge_ptr[-1])
    edge_index = np.empty((2, total_edges), dtype=np.int16)
    if total_edges > 0:
        nvg_time_int_fill_local_batch(t_all, y_all, node_ptr, edge_ptr, edge_index)
    return edge_index, counts


@njit(cache=True)
def dual_nvg_time_int_count_batch(
    t_all: np.ndarray,
    y_all: np.ndarray,
    node_ptr: np.ndarray,
) -> np.ndarray:
    """Count exact int64 time-space dual (upper union lower, deduplicated) NVG edges."""
    n_total = t_all.size
    if y_all.size != n_total:
        raise ValueError("t_all and y_all length mismatch")
    n_graphs = node_ptr.size - 1
    counts = np.empty(n_graphs, np.int32)
    for g in range(n_graphs):
        lo = node_ptr[g]
        hi = node_ptr[g + 1]
        if lo < 0 or hi < lo or hi > n_total:
            raise ValueError("node_ptr out of bounds")
        n = hi - lo
        if n > MAX_COMPACT_NODES_PER_GRAPH:
            raise ValueError("graph node count exceeds int16 endpoint limit")
        if n <= 1:
            counts[g] = 0
            continue
        m = 0
        for i in range(n - 1):
            ti = np.int64(t_all[lo + i])
            yi = np.int64(y_all[lo + i])
            init_dy = np.int64(y_all[lo + i + 1]) - yi
            init_dt = np.int64(t_all[lo + i + 1]) - ti
            max_dy = init_dy
            max_dt = init_dt
            min_dy = init_dy
            min_dt = init_dt
            m += 1
            for j in range(i + 2, n):
                dy = np.int64(y_all[lo + j]) - yi
                dt = np.int64(t_all[lo + j]) - ti
                if dy * max_dt > max_dy * dt:
                    m += 1
                    max_dy = dy
                    max_dt = dt
                elif dy * min_dt < min_dy * dt:
                    m += 1
                    min_dy = dy
                    min_dt = dt
        counts[g] = m
    return counts


@njit(cache=True)
def dual_nvg_time_int_fill_local_batch(
    t_all: np.ndarray,
    y_all: np.ndarray,
    node_ptr: np.ndarray,
    edge_ptr: np.ndarray,
    edge_index_out: np.ndarray,
) -> None:
    """Fill subgraph-local ``int16 [2, E]`` dual NVG ``edge_index`` (``src < dst``, sorted, unique)."""
    n_total = t_all.size
    if y_all.size != n_total:
        raise ValueError("t_all and y_all length mismatch")
    if edge_ptr.size != node_ptr.size:
        raise ValueError("edge_ptr and node_ptr length mismatch")
    if edge_index_out.ndim != 2 or edge_index_out.shape[0] != 2:
        raise ValueError("edge_index_out must have shape [2, E]")
    out_cap = edge_index_out.shape[1]
    n_graphs = node_ptr.size - 1
    for g in range(n_graphs):
        lo = node_ptr[g]
        hi = node_ptr[g + 1]
        if lo < 0 or hi < lo or hi > n_total:
            raise ValueError("node_ptr out of bounds")
        pos = edge_ptr[g]
        end_pos = edge_ptr[g + 1]
        if pos < 0 or end_pos < pos or end_pos > out_cap:
            raise ValueError("edge_ptr out of bounds")
        n = hi - lo
        if n > MAX_COMPACT_NODES_PER_GRAPH:
            raise ValueError("graph node count exceeds int16 endpoint limit")
        if n <= 1:
            if pos != end_pos:
                raise ValueError("edge_ptr count mismatch for graph with <= 1 node")
            continue
        for i in range(n - 1):
            ti = np.int64(t_all[lo + i])
            yi = np.int64(y_all[lo + i])
            init_dy = np.int64(y_all[lo + i + 1]) - yi
            init_dt = np.int64(t_all[lo + i + 1]) - ti
            max_dy = init_dy
            max_dt = init_dt
            min_dy = init_dy
            min_dt = init_dt
            if pos >= end_pos:
                raise ValueError("edge_ptr capacity overflow")
            edge_index_out[0, pos] = np.int16(i)
            edge_index_out[1, pos] = np.int16(i + 1)
            pos += 1
            for j in range(i + 2, n):
                dy = np.int64(y_all[lo + j]) - yi
                dt = np.int64(t_all[lo + j]) - ti
                if dy * max_dt > max_dy * dt:
                    if pos >= end_pos:
                        raise ValueError("edge_ptr capacity overflow")
                    edge_index_out[0, pos] = np.int16(i)
                    edge_index_out[1, pos] = np.int16(j)
                    pos += 1
                    max_dy = dy
                    max_dt = dt
                elif dy * min_dt < min_dy * dt:
                    if pos >= end_pos:
                        raise ValueError("edge_ptr capacity overflow")
                    edge_index_out[0, pos] = np.int16(i)
                    edge_index_out[1, pos] = np.int16(j)
                    pos += 1
                    min_dy = dy
                    min_dt = dt
        if pos != end_pos:
            raise ValueError("edge_ptr end mismatch")


def build_dual_nvg_time_int_batch(
    t_all: np.ndarray,
    y_all: np.ndarray,
    node_ptr: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(local_edge_index [2, E] int16, edge_counts [G] int32)`` for dual NVG."""
    if t_all.ndim != 1 or y_all.ndim != 1 or t_all.size != y_all.size:
        raise ValueError(
            f"t_all ({t_all.shape}) and y_all ({y_all.shape}) must be 1-D arrays of equal length"
        )
    if node_ptr.ndim != 1 or node_ptr.size < 1:
        raise ValueError(f"node_ptr must be a non-empty 1-D array, got shape {node_ptr.shape}")
    if int(node_ptr[0]) != 0 or int(node_ptr[-1]) != t_all.size:
        raise ValueError(
            f"node_ptr endpoints [{int(node_ptr[0])}, {int(node_ptr[-1])}] do not span {t_all.size} nodes"
        )
    node_counts = np.diff(node_ptr)
    if np.any(node_counts < 0) or np.any(node_counts > MAX_COMPACT_NODES_PER_GRAPH):
        raise ValueError(f"node_ptr graph counts must lie in [0, {MAX_COMPACT_NODES_PER_GRAPH}]")
    if _can_vectorize_20(t_all, y_all, node_counts):
        return _edges_from_masks(_visibility_masks_20(t_all, y_all, True))
    counts = dual_nvg_time_int_count_batch(t_all, y_all, node_ptr)
    edge_ptr = np.empty(counts.size + 1, dtype=np.int64)
    edge_ptr[0] = 0
    np.cumsum(counts, dtype=np.int64, out=edge_ptr[1:])
    total_edges = int(edge_ptr[-1])
    edge_index = np.empty((2, total_edges), dtype=np.int16)
    if total_edges > 0:
        dual_nvg_time_int_fill_local_batch(t_all, y_all, node_ptr, edge_ptr, edge_index)
    return edge_index, counts


@njit(cache=True)
def fill_compact_node_features_batch(
    t_u16: np.ndarray,
    y_i16: np.ndarray,
    node_ptr: np.ndarray,
    beat_span_samples: np.ndarray,
    sampling_rate: float,
    quant_scale: float,
    feature_codes: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Materialize ``(node_x [N, F] float32, node_t [N] float32)`` from compact integer nodes.

    Matches :func:`dataset.kernels.fill_node_features` identically:
    ``node_t = float32(float64(t_u16) / fs)`` and
    ``t_norm_beat = node_t / float32(beat_span_sec)`` (or 1.0 when span <= 1e-12).
    """
    n_nodes = t_u16.size
    if y_i16.size != n_nodes:
        raise ValueError("t_u16 and y_i16 length mismatch")
    n_graphs = node_ptr.size - 1
    if beat_span_samples.size != n_graphs:
        raise ValueError("beat_span_samples length disagrees with node_ptr")
    if n_graphs > 0 and (node_ptr[0] != 0 or node_ptr[n_graphs] != n_nodes):
        raise ValueError("node_ptr does not span t_u16")
    n_features = feature_codes.size
    node_x = np.empty((n_nodes, n_features), np.float32)
    node_t = np.empty(n_nodes, np.float32)
    inv_q = np.float64(1.0) / np.float64(quant_scale)
    fs = np.float64(sampling_rate)

    for g in range(n_graphs):
        lo = node_ptr[g]
        hi = node_ptr[g + 1]
        if lo < 0 or hi < lo or hi > n_nodes:
            raise ValueError("node_ptr out of bounds")
        k_nodes = hi - lo
        span_sec = np.float64(beat_span_samples[g]) / fs
        denom = np.float32(span_sec if span_sec > 1e-12 else 1.0)
        for k in range(k_nodes):
            idx = lo + k
            node_t[idx] = np.float32(np.float64(t_u16[idx]) / fs)
        for c in range(n_features):
            feat = feature_codes[c]
            if feat == FEATURE_AMPLITUDE:
                for k in range(k_nodes):
                    idx = lo + k
                    node_x[idx, c] = np.float32(np.float64(y_i16[idx]) * inv_q)
            elif feat == FEATURE_T_NORM_BEAT:
                for k in range(k_nodes):
                    idx = lo + k
                    node_x[idx, c] = node_t[idx] / denom
            else:
                for k in range(k_nodes):
                    idx = lo + k
                    if k < k_nodes - 1:
                        node_x[idx, c] = node_t[idx + 1] - node_t[idx]
                    else:
                        node_x[idx, c] = np.float32(0.0)

    return node_x, node_t
