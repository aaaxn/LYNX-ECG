"""Compact node-only v2 exam and batch readers for :class:`training.dataset.ExamGraphDataset`."""

from __future__ import annotations

from typing import TYPE_CHECKING

import h5py
import numpy as np
import torch
from numba import njit

from dataset.nvg_int import (
    build_dual_nvg_time_int_batch,
    build_nvg_time_int_batch,
    fill_compact_node_features_batch,
)
from dataset.schema import active_lead_positions, beat_boundary_types
from dataset.vw_pip import MAX_COMPACT_NODES_PER_GRAPH
from training.beat_timing import BEAT_FEATURE_NAMES, beat_timing
from training.packed_batch import PackedBatch
from training.subgraph_representation import materialize_subgraph_representation

if TYPE_CHECKING:
    from training.dataset import ExamGraphDataset, HierData


@njit(cache=True)
def _compact_metadata(
    exams: np.ndarray,
    graph_at: np.ndarray,
    starts: np.ndarray,
    counts: np.ndarray,
    beat_ptr: np.ndarray,
    masks: np.ndarray,
    leads: np.ndarray,
    polarity: np.ndarray,
    beat_start: np.ndarray,
    beat_end: np.ndarray,
    peak: np.ndarray,
    dropped: np.ndarray,
    fs: float,
    timing: bool,
):
    """Expand lead-major graph metadata and build chains in retained graph order."""
    n = graph_at[-1]
    nodes = np.empty(n, np.int32)
    lead = np.empty(n, np.int16)
    beat = np.empty(n, np.int64)
    spans = np.empty(n, np.int64)
    keep = np.empty(n, np.bool_)
    exam_graphs = np.empty(len(exams), np.int32)
    edges = np.empty((2, 2 * n), np.int32)
    step = np.empty(2 * n, np.int8)
    nt = n if timing else 0
    features = np.empty((nt, len(BEAT_FEATURE_NAMES)), np.float32)
    offsets = np.empty(nt, np.float32)
    rpeaks = np.empty(nt, np.float32)
    kept = 0
    edge = 0
    longest = 0
    for k in range(len(exams)):
        exam = exams[k]
        first = beat_ptr[exam]
        size = beat_ptr[exam + 1] - first
        longest = max(longest, size)
        base = graph_at[k]
        g = base
        before = kept
        for pos in range(leads.size):
            if not (masks[exam] & (1 << pos)):
                continue
            active = not (dropped[k] & (1 << pos))
            for b in range(size):
                j = first + b
                nodes[g] = counts[starts[k] + g - base]
                lead[g] = leads[pos]
                beat[g] = b
                spans[g] = np.int64(beat_end[j]) - np.int64(beat_start[j])
                keep[g] = active
                if active:
                    if b:
                        edges[0, edge] = edges[1, edge + 1] = kept - 1
                        edges[1, edge] = edges[0, edge + 1] = kept
                        step[edge] = 1
                        step[edge + 1] = -1
                        edge += 2
                    kept += 1
                if timing:
                    if g == base + b:
                        r = peak[j] / fs
                        start = beat_start[j] / fs
                        prev = r - peak[j - 1] / fs if b else 0.0
                        nxt = peak[j + 1] / fs - r if b + 1 < size else 0.0
                        present = int(prev > 0) + int(nxt > 0)
                        mean = (prev + nxt) / max(1, present)
                        offsets[g] = np.float32(r - start)
                        rpeaks[g] = np.float32(r)
                        features[g, 0] = prev
                        features[g, 1] = nxt
                        features[g, 2] = beat_end[j] / fs - start + 1.0 / fs
                        features[g, 3] = np.log(nxt / prev) if present == 2 else 0.0
                        features[g, 4] = 60.0 / max(mean, 1e-3) / 100.0 if present else 0.0
                        features[g, 5] = r / 10.0
                        features[g, 6] = b == 0 and size > 1
                        features[g, 7] = b == size - 1 and size > 1
                        features[g, 8] = size == 1
                        features[g, 10] = np.log(max(np.float64(spans[g] + 1), 1.0))
                    else:
                        offsets[g] = offsets[base + b]
                        rpeaks[g] = rpeaks[base + b]
                        for col in range(len(BEAT_FEATURE_NAMES)):
                            features[g, col] = features[base + b, col]
                    features[g, 9] = polarity[exam, pos]
                g += 1
        exam_graphs[k] = kept - before
    return (
        nodes,
        lead,
        beat,
        spans,
        keep,
        exam_graphs,
        edges[:, :edge].copy(),
        step[:edge],
        longest,
        features,
        offsets,
        rpeaks,
    )


@njit(cache=True)
def _valid_compact_times(t: np.ndarray, ptr: np.ndarray, spans: np.ndarray) -> bool:
    for g in range(len(spans)):
        lo, hi = ptr[g], ptr[g + 1]
        if t[hi - 1] > spans[g]:
            return False
        for i in range(lo + 1, hi):
            if t[i] <= t[i - 1]:
                return False
    return True


@njit(cache=True)
def _relative_times(t: np.ndarray, ptr: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    relative = np.empty_like(t)
    for g in range(len(offsets)):
        for i in range(ptr[g], ptr[g + 1]):
            relative[i] = t[i] - offsets[g]
    return relative


def _read_compact_nodes(
    dataset: h5py.Dataset, lo: np.ndarray, hi: np.ndarray, at: np.ndarray, dtype: type
) -> np.ndarray:
    """Merge adjacent runs without sorting or deduplicating sampler positions."""
    out = np.empty(at[-1], dtype=dtype)
    if np.any(lo < 0) or np.any(hi <= lo) or np.any(hi > dataset.size):
        for i in range(len(lo)):
            dataset.read_direct(out, np.s_[lo[i] : hi[i]], np.s_[at[i] : at[i + 1]])
        return out
    starts = np.r_[0, np.flatnonzero(hi[:-1] != lo[1:]) + 1]
    ends = np.r_[starts[1:], len(lo)]
    for i, j in zip(starts, ends, strict=True):
        out[at[i] : at[j]] = dataset[lo[i] : hi[j - 1]]
    return out


def expand_compact_exam_meta(
    ds: ExamGraphDataset, exam_idx: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray] | None]:
    """Return ``(graph_lead, graph_beat, graph_nodes, beat_span_samples, beat_fields)``."""
    arr = ds._arrays
    assert (
        arr.exam_beat_ptr is not None
        and arr.exam_lead_mask is not None
        and arr.exam_lead_polarity is not None
        and arr.graph_leads is not None
        and arr.beat_start is not None
        and arr.beat_end is not None
        and arr.beat_rpeak is not None
        and arr.graph_n_nodes is not None
    )
    g_start = int(ds.exam_to_graph_start[exam_idx])
    g_end = int(ds.exam_to_graph_end[exam_idx])
    b_start = int(arr.exam_beat_ptr[exam_idx])
    b_end = int(arr.exam_beat_ptr[exam_idx + 1])
    n_beats = b_end - b_start
    mask = int(arr.exam_lead_mask[exam_idx])
    pos = active_lead_positions(mask, int(arr.graph_leads.size))
    n_active = int(pos.size)
    if (g_end - g_start) != n_active * n_beats:
        raise RuntimeError(
            f"Compact exam {exam_idx} graph count {g_end - g_start} disagrees with "
            f"{n_active} active leads x {n_beats} beats"
        )
    graph_lead = np.repeat(arr.graph_leads[pos].astype(np.int64), n_beats)
    graph_beat = np.tile(np.arange(n_beats, dtype=np.int64), n_active)
    graph_nodes = arr.graph_n_nodes[g_start:g_end].astype(np.int64)
    beat_s = arr.beat_start[b_start:b_end].astype(np.int64)
    beat_e = arr.beat_end[b_start:b_end].astype(np.int64)
    beat_spans = beat_e - beat_s
    beat_span_samples = np.tile(beat_spans, n_active)
    if not ds.beat_timing:
        return graph_lead, graph_beat, graph_nodes, beat_span_samples, None
    beat_r = arr.beat_rpeak[b_start:b_end].astype(np.int64)
    fields = {
        "graph_r_peak_sample": np.tile(beat_r, n_active),
        "graph_start_sample": np.tile(beat_s, n_active),
        "graph_end_sample": np.tile(beat_e, n_active),
        "graph_boundary_type": np.tile(beat_boundary_types(n_beats), n_active),
        "graph_rpeak_polarity": np.repeat(arr.exam_lead_polarity[exam_idx, pos], n_beats),
        "graph_original_num_nodes": np.tile(beat_spans + 1, n_active),
    }
    return graph_lead, graph_beat, graph_nodes, beat_span_samples, fields


def check_compact_kernel_bounds(
    t_u16: np.ndarray,
    y_i16: np.ndarray,
    node_ptr: np.ndarray,
    beat_span_samples: np.ndarray,
) -> None:
    if t_u16.ndim != 1 or y_i16.ndim != 1 or t_u16.size != y_i16.size:
        raise ValueError(f"compact_nodes_v2 node arrays mismatch: t={t_u16.shape}, y={y_i16.shape}")
    if node_ptr.ndim != 1 or node_ptr.size < 2:
        raise ValueError(f"compact_nodes_v2 invalid node_ptr shape {node_ptr.shape}")
    if beat_span_samples.size != node_ptr.size - 1:
        raise ValueError(
            f"compact_nodes_v2 beat_span_samples ({beat_span_samples.size}) disagrees "
            f"with graph count ({node_ptr.size - 1})"
        )
    if int(node_ptr[0]) != 0 or int(node_ptr[-1]) != t_u16.size:
        raise ValueError(
            f"compact_nodes_v2 node_ptr endpoints [{int(node_ptr[0])}, {int(node_ptr[-1])}] "
            f"disagree with node slice length {t_u16.size}"
        )
    node_counts = np.diff(node_ptr)
    if np.any(node_counts < 2) or np.any(node_counts > MAX_COMPACT_NODES_PER_GRAPH):
        raise ValueError(
            f"compact_nodes_v2 graph node count outside [2, {MAX_COMPACT_NODES_PER_GRAPH}]"
        )


def validate_compact_nodes(
    t_u16: np.ndarray,
    local_node_ptr: np.ndarray,
    beat_span_samples: np.ndarray,
) -> None:
    if t_u16.ndim != 1 or local_node_ptr.ndim != 1 or local_node_ptr.size < 2:
        raise ValueError("compact_nodes_v2 malformed node or pointer array")
    if int(local_node_ptr[0]) != 0 or int(local_node_ptr[-1]) != t_u16.size:
        raise ValueError(
            f"compact_nodes_v2 node_ptr [{int(local_node_ptr[0])}, {int(local_node_ptr[-1])}] "
            f"does not match t_u16 length {t_u16.size}"
        )
    if beat_span_samples.size != local_node_ptr.size - 1:
        raise ValueError("compact_nodes_v2 beat_span_samples length mismatch")
    node_counts = np.diff(local_node_ptr)
    if np.any(node_counts < 2) or np.any(node_counts > MAX_COMPACT_NODES_PER_GRAPH):
        raise ValueError(
            f"compact_nodes_v2 graph node count outside [2, {MAX_COMPACT_NODES_PER_GRAPH}]"
        )
    max_t = np.repeat(beat_span_samples, node_counts)
    if max_t.size != t_u16.size:
        raise ValueError("compact_nodes_v2 expanded beat span length disagrees with t_u16")
    if np.any(t_u16.astype(np.int64) > max_t):
        raise ValueError("compact_nodes_v2 node_t_sample exceeds beat span")
    if t_u16.size > 1:
        within = np.ones(t_u16.size - 1, dtype=bool)
        within[local_node_ptr[1:-1] - 1] = False
        if np.any((t_u16[1:].astype(np.int64) <= t_u16[:-1].astype(np.int64)) & within):
            raise ValueError("compact_nodes_v2 node_t_sample is not strictly increasing")


def read_compact_exam(ds: ExamGraphDataset, item_idx: int, exam_idx: int) -> HierData:
    from training.dataset import HierData, _build_super_edges

    validate = not bool(ds._validated_items[item_idx])
    dsets = ds.datasets
    arr = ds._arrays
    assert arr.exam_node_ptr is not None and ds._compact_feature_codes is not None

    g_start = int(ds.exam_to_graph_start[exam_idx])
    g_end = int(ds.exam_to_graph_end[exam_idx])
    num_subgraphs = g_end - g_start
    if num_subgraphs == 0:
        raise RuntimeError(f"Exam {exam_idx} (id={ds.exam_id[exam_idx]!r}) has no subgraphs")

    graph_lead, graph_beat, node_counts, beat_span_samples, fields = expand_compact_exam_meta(
        ds, exam_idx
    )
    n_start = int(arr.exam_node_ptr[exam_idx])
    n_end = int(arr.exam_node_ptr[exam_idx + 1])
    t_u16 = np.asarray(dsets["node_t_sample"][n_start:n_end], dtype=np.uint16)
    y_i16 = np.asarray(dsets["node_y_q"][n_start:n_end], dtype=np.int16)

    local_node_ptr = np.empty(num_subgraphs + 1, dtype=np.int64)
    local_node_ptr[0] = 0
    np.cumsum(node_counts, dtype=np.int64, out=local_node_ptr[1:])
    check_compact_kernel_bounds(t_u16, y_i16, local_node_ptr, beat_span_samples)
    if validate:
        validate_compact_nodes(t_u16, local_node_ptr, beat_span_samples)

    node_x, node_t = fill_compact_node_features_batch(
        t_u16,
        y_i16,
        local_node_ptr,
        beat_span_samples,
        arr.sampling_rate,
        arr.amplitude_quant_scale,
        ds._compact_feature_codes,
    )

    if ds.subgraph_representation.adjacency == "stored_visibility":
        edge_local_i16, edge_counts = build_nvg_time_int_batch(t_u16, y_i16, local_node_ptr)
        local_edge_ptr = np.empty(num_subgraphs + 1, dtype=np.int64)
        local_edge_ptr[0] = 0
        np.cumsum(edge_counts, dtype=np.int64, out=local_edge_ptr[1:])
        edge_offsets = np.repeat(local_node_ptr[:-1], edge_counts)
        edge_index = edge_local_i16.astype(np.int64) + edge_offsets[None, :]
    elif ds.subgraph_representation.adjacency == "dual_visibility":
        edge_local_i16, edge_counts = build_dual_nvg_time_int_batch(t_u16, y_i16, local_node_ptr)
        local_edge_ptr = np.empty(num_subgraphs + 1, dtype=np.int64)
        local_edge_ptr[0] = 0
        np.cumsum(edge_counts, dtype=np.int64, out=local_edge_ptr[1:])
        edge_offsets = np.repeat(local_node_ptr[:-1], edge_counts)
        edge_index = edge_local_i16.astype(np.int64) + edge_offsets[None, :]
    else:
        edge_index = np.empty((2, 0), dtype=np.int64)
        local_edge_ptr = np.zeros(num_subgraphs + 1, dtype=np.int64)

    edge_index, edge_attr = materialize_subgraph_representation(
        edge_index,
        local_node_ptr,
        node_t,
        node_x,
        ds.edge_attr_names,
        ds.subgraph_representation,
        local_edge_ptr=local_edge_ptr,
        symmetrize_edges=ds.symmetrize_edges,
        validate=validate,
    )

    subgraph_node_batch = np.repeat(np.arange(num_subgraphs, dtype=np.int64), node_counts)
    super_edge_index, super_edge_step = _build_super_edges(
        graph_lead, graph_beat, validate=validate
    )
    if validate:
        ds._validated_items[item_idx] = True

    timing: dict[str, torch.Tensor] = {}
    if ds.beat_timing:
        assert fields is not None
        node_rpeak_t, beat_feat, beat_rpeak_t = beat_timing(
            graph_lead, fields, node_counts, node_t, arr.sampling_rate
        )
        timing = {
            "node_rpeak_t": torch.from_numpy(node_rpeak_t),
            "beat_feat": torch.from_numpy(beat_feat),
            "beat_rpeak_t": torch.from_numpy(beat_rpeak_t),
        }

    return HierData(
        x=torch.from_numpy(np.ascontiguousarray(node_x)).float(),
        edge_index=torch.from_numpy(np.ascontiguousarray(edge_index)).long(),
        edge_attr=torch.from_numpy(np.ascontiguousarray(edge_attr)).float(),
        subgraph_node_batch=torch.from_numpy(subgraph_node_batch).long(),
        super_edge_index=torch.from_numpy(super_edge_index).long(),
        super_edge_step=torch.from_numpy(super_edge_step).long(),
        subgraph_lead=torch.from_numpy(graph_lead).long(),
        subgraph_exam=torch.zeros(num_subgraphs, dtype=torch.long),
        subgraph_beat=torch.from_numpy(graph_beat).long(),
        y=torch.from_numpy(arr.exam_labels[exam_idx].astype(np.float32)),
        **timing,
    )


def read_compact_batch(ds: ExamGraphDataset, indices: list[int]) -> PackedBatch:
    dsets = ds.datasets
    arr = ds._arrays
    assert (
        arr.exam_node_ptr is not None
        and ds._compact_feature_codes is not None
        and arr.exam_beat_ptr is not None
        and arr.exam_lead_mask is not None
        and arr.exam_lead_polarity is not None
        and arr.graph_leads is not None
        and arr.beat_start is not None
        and arr.beat_end is not None
        and arr.beat_rpeak is not None
        and arr.graph_n_nodes is not None
    )
    items = np.asarray(indices, dtype=np.int64)
    exams = ds.exam_indices[items]
    g_start = ds.exam_to_graph_start[exams]
    g_end = ds.exam_to_graph_end[exams]
    if np.any(g_end == g_start):
        bad = int(exams[np.flatnonzero(g_end == g_start)[0]])
        raise RuntimeError(f"Exam {bad} (id={ds.exam_id[bad]!r}) has no subgraphs")
    if not exams.size:
        raise ValueError("compact_nodes_v2 cannot build an empty batch")
    n_lo = arr.exam_node_ptr[exams]
    n_hi = arr.exam_node_ptr[exams + 1]
    node_at = np.r_[0, np.cumsum(n_hi - n_lo, dtype=np.int64)]
    graph_at = np.r_[0, np.cumsum(g_end - g_start, dtype=np.int64)]
    b_lo, b_hi = arr.exam_beat_ptr[exams], arr.exam_beat_ptr[exams + 1]
    masks = arr.exam_lead_mask[exams] & ((1 << arr.graph_leads.size) - 1)
    mismatch = (g_end - g_start) != np.bitwise_count(masks) * (b_hi - b_lo)
    if mismatch.any():
        expand_compact_exam_meta(ds, int(exams[np.flatnonzero(mismatch)[0]]))
    if (
        np.any(g_start < 0)
        or np.any(g_end > arr.graph_n_nodes.size)
        or np.any(b_lo < 0)
        or np.any(b_hi > min(arr.beat_start.size, arr.beat_end.size, arr.beat_rpeak.size))
        or np.any(b_hi <= b_lo)
    ):
        raise ValueError("compact_nodes_v2 invalid exam bounds")

    t_u16 = _read_compact_nodes(dsets["node_t_sample"], n_lo, n_hi, node_at, np.uint16)
    y_i16 = _read_compact_nodes(dsets["node_y_q"], n_lo, n_hi, node_at, np.int16)
    dropped = np.zeros(len(exams), dtype=np.uint16)
    if ds.augment is not None and ds.augment.lead_dropout_p > 0:
        positions = np.argsort(arr.graph_leads)
        lead_bits = 1 << positions
        for k, mask in enumerate(masks):
            active = lead_bits[(mask & lead_bits) != 0]
            if active.size < 2 or ds.rng.random() >= ds.augment.lead_dropout_p:
                continue
            count = min(int(ds.rng.integers(1, ds.augment.lead_dropout_max + 1)), active.size - 1)
            dropped[k] = ds.rng.choice(active, size=count, replace=False).sum()

    (
        graph_nodes,
        graph_lead,
        graph_beat,
        spans,
        keep,
        exam_graphs,
        super_edges,
        super_step,
        max_lead_beats,
        features,
        offsets,
        rpeaks,
    ) = _compact_metadata(
        exams,
        graph_at,
        g_start,
        arr.graph_n_nodes,
        arr.exam_beat_ptr,
        arr.exam_lead_mask,
        arr.graph_leads,
        arr.exam_lead_polarity,
        arr.beat_start,
        arr.beat_end,
        arr.beat_rpeak,
        dropped,
        arr.sampling_rate,
        ds.beat_timing,
    )
    ptr = np.r_[0, np.cumsum(graph_nodes, dtype=np.int64)]
    validate = ~ds._validated_items[items]
    if validate.any():
        if (
            np.any(ptr[graph_at] != node_at)
            or graph_nodes.min() < 2
            or graph_nodes.max() > MAX_COMPACT_NODES_PER_GRAPH
            or not _valid_compact_times(t_u16, ptr, spans)
        ):
            for k in np.flatnonzero(validate):
                lo, hi = graph_at[k], graph_at[k + 1]
                validate_compact_nodes(
                    t_u16[node_at[k] : node_at[k + 1]], ptr[lo : hi + 1] - ptr[lo], spans[lo:hi]
                )
        ds._validated_items[items] = True
    check_compact_kernel_bounds(t_u16, y_i16, ptr, spans)
    if not keep.all():
        node_keep = np.repeat(keep, graph_nodes)
        t_u16, y_i16 = t_u16[node_keep], y_i16[node_keep]
        graph_nodes, graph_lead, graph_beat = (
            graph_nodes[keep],
            graph_lead[keep],
            graph_beat[keep],
        )
        spans = spans[keep]
        ptr = np.r_[0, np.cumsum(graph_nodes, dtype=np.int64)]
        if ds.beat_timing:
            features, offsets, rpeaks = features[keep], offsets[keep], rpeaks[keep]
    node_x, node_t = fill_compact_node_features_batch(
        t_u16,
        y_i16,
        ptr,
        spans,
        arr.sampling_rate,
        arr.amplitude_quant_scale,
        ds._compact_feature_codes,
    )
    timing: dict[str, torch.Tensor] = {}
    if ds.beat_timing:
        timing = {
            "node_rpeak_t": torch.from_numpy(_relative_times(node_t, ptr, offsets)),
            "beat_feat": torch.from_numpy(features),
            "beat_rpeak_t": torch.from_numpy(rpeaks),
        }
    build = (
        build_dual_nvg_time_int_batch
        if ds.subgraph_representation.adjacency == "dual_visibility"
        else build_nvg_time_int_batch
    )
    edge_index, graph_edges = build(t_u16, y_i16, ptr)
    if ds.augment is not None:
        ds._jitter_amplitude(node_x, graph_lead, graph_nodes, exam_graphs)
    return PackedBatch(
        x=torch.from_numpy(node_x),
        node_t=torch.from_numpy(node_t),
        edge_index=torch.from_numpy(edge_index),
        graph_nodes=torch.from_numpy(graph_nodes),
        graph_edges=torch.from_numpy(graph_edges),
        graph_lead=torch.from_numpy(graph_lead),
        graph_beat=torch.from_numpy(graph_beat),
        exam_graphs=torch.from_numpy(exam_graphs),
        super_edge_index=torch.from_numpy(super_edges),
        super_edge_step=torch.from_numpy(super_step),
        y=torch.from_numpy(arr.exam_labels[exams].astype(np.float32).reshape(-1)),
        edge_attr_names=tuple(ds.edge_attr_names),
        max_lead_beats=max_lead_beats,
        max_beat_nodes=int(graph_nodes.max()),
        **timing,
    )
