"""Dataset QA: check a built HDF5 against the stored-graph contract.

QA runs the two checks the loader runs on every open,
:func:`dataset.schema.require_dataset_contract` (datasets, dtypes, root
attributes, labels, and their binding to ``config_json``) and
:func:`dataset.schema.graph_exam_boundaries` (graph ownership). Then it runs
the checks that read every graph, which the loader cannot afford:

- each dataset has the length of its axis;
- every ``exam_id`` is unique, so no exam counts twice in training or metrics;
- the CSR pointers start at 0, end at the node and edge counts, give each
  graph at least one node, and agree with ``graph_reduced_num_nodes``;
- edges are graph-local with ``src < dst``;
- ``node_t`` strictly increases within each graph and equals
  ``(node_original_sample - graph_start_sample) / sampling_rate``;
- ``node_x`` is finite.

With finite ``node_x``, increasing ``node_t``, and ``src < dst``, the derived
edge attributes are finite and ``delta_t > 0``, so QA does not derive them.

The first violation raises ``ValueError`` and names the graph.
"""

from __future__ import annotations

import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from pathlib import Path

import h5py
import numpy as np

from dataset.nvg_int import nvg_time_int_count_batch
from dataset.schema import (
    COMPACT_V2_DATASET_SPECS,
    DATASET_SPECS,
    decode_vlen_str,
    graph_exam_boundaries,
    is_compact_v2_file,
    popcount_u16,
    require_dataset_contract,
)
from dataset.vcg_rpeaks import MAX_COMPACT_BEAT_SPAN
from dataset.vw_pip import MAX_COMPACT_NODES_PER_GRAPH, verify_compact_anchors

NODES_PER_TASK = 1 << 22


class GraphQAError(ValueError):
    pass


# node_t is float32 seconds; one float32 step at 20 s is about 2e-6.
NODE_T_TOLERANCE = 1e-5


def validate_dataset(h5_path: Path, *, workers: int = 1, per_graph: bool = True) -> None:
    """Raise ``ValueError`` on the first contract violation in ``h5_path``.

    ``per_graph=False`` skips the checks that read every graph.
    """
    with h5py.File(h5_path, "r") as f:
        require_dataset_contract(f, h5_path)
        if is_compact_v2_file(f):
            _validate_compact_v2_root(f, h5_path)
            n_exams = int(f["exam_id"].shape[0])
            n_nodes = int(f["node_t_sample"].shape[0])
            num_graph_leads = len(f.attrs["graph_leads"])
            compact = True
        else:
            compact = False
            n_exams = int(f["exam_id"].shape[0])
            n_graphs = int(f["graph_exam_index"].shape[0])
            n_nodes = int(f["node_x"].shape[0])
            n_edges = int(f["edge_index"].shape[1])
            axis_shapes = {
                "exam": (n_exams,),
                "graph": (n_graphs,),
                "graph_ptr": (n_graphs + 1,),
                "node": (n_nodes,),
                "edge": (2, n_edges),
            }
            widths = {
                None: (),
                "num_label_classes": (len(f.attrs["exam_label_names"]),),
                "node_feature_dim": (len(f.attrs["node_feature_names"]),),
            }
            for spec in DATASET_SPECS:
                expected = axis_shapes[spec.kind] + widths[spec.width_key]
                if spec.name in f and f[spec.name].shape != expected:
                    raise ValueError(f"{spec.name} shape {f[spec.name].shape}, expected {expected}")
            exam_ids, counts = np.unique(f["exam_id"][:], return_counts=True)
            if np.any(counts > 1):
                duplicate = decode_vlen_str(exam_ids[np.argmax(counts > 1)])
                raise ValueError(f"exam_id {duplicate!r} appears more than once")
            graph_exam_boundaries(f["graph_exam_index"], n_exams)
            for name, total in (("graph_node_ptr", n_nodes), ("graph_edge_ptr", n_edges)):
                first, last = int(f[name][0]), int(f[name][-1])
                if first != 0 or last != total:
                    raise ValueError(f"{name} spans [{first}, {last}], expected [0, {total}]")
            sampling_rate = int(f.attrs["sampling_rate"])

    if not per_graph:
        return
    if compact:
        if n_exams == 0:
            return
        n_tasks = min(n_exams, max(-(-n_nodes // NODES_PER_TASK), 4 * workers))
        bounds = np.linspace(0, n_exams, n_tasks + 1, dtype=np.int64).tolist()
        ranges_v2 = (repeat(h5_path), bounds[:-1], bounds[1:], repeat(num_graph_leads))
        if workers == 1:
            for _ in map(_check_compact_exams, *ranges_v2):
                pass
            return
        pool = ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"))
        try:
            for _ in pool.map(_check_compact_exams, *ranges_v2):
                pass
        finally:
            pool.shutdown(cancel_futures=True)
        return
    n_tasks = min(n_graphs, max(-(-n_nodes // NODES_PER_TASK), 4 * workers))
    bounds = np.linspace(0, n_graphs, n_tasks + 1, dtype=np.int64).tolist()
    ranges = (repeat(h5_path), bounds[:-1], bounds[1:], repeat(sampling_rate))
    if workers == 1:
        for _ in map(_check_graphs, *ranges):
            pass
        return
    pool = ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"))
    try:
        for _ in pool.map(_check_graphs, *ranges):
            pass
    finally:
        pool.shutdown(cancel_futures=True)


def _validate_compact_v2_root(f: h5py.File, h5_path: Path) -> None:
    n_exams = int(f["exam_id"].shape[0])
    n_beats = int(f["beat_start"].shape[0])
    n_graphs = int(f["graph_n_nodes"].shape[0])
    n_nodes = int(f["node_t_sample"].shape[0])
    num_graph_leads = len(f.attrs["graph_leads"])
    axis_shapes = {
        "exam": (n_exams,),
        "exam_ptr": (n_exams + 1,),
        "beat": (n_beats,),
        "graph": (n_graphs,),
        "node": (n_nodes,),
    }
    widths = {
        None: (),
        "num_label_classes": (len(f.attrs["exam_label_names"]),),
        "num_graph_leads": (num_graph_leads,),
    }
    for spec in COMPACT_V2_DATASET_SPECS:
        expected = axis_shapes[spec.kind] + widths[spec.width_key]
        if spec.name in f and f[spec.name].shape != expected:
            raise ValueError(f"{spec.name} shape {f[spec.name].shape}, expected {expected}")
    exam_ids, counts = np.unique(f["exam_id"][:], return_counts=True)
    if np.any(counts > 1):
        duplicate = decode_vlen_str(exam_ids[np.argmax(counts > 1)])
        raise ValueError(f"exam_id {duplicate!r} appears more than once")
    for ptr_name in ("exam_beat_ptr", "exam_graph_ptr", "exam_node_ptr"):
        ptr = f[ptr_name][:]
        if np.any(np.diff(ptr) <= 0):
            bad = int(np.flatnonzero(np.diff(ptr) <= 0)[0])
            raise ValueError(f"{h5_path}: {ptr_name} does not strictly increase at exam {bad}")
    masks = f["exam_lead_mask"][:]
    invalid_mask = np.uint16(0xFFFF ^ ((1 << num_graph_leads) - 1))
    invalid_bits = masks & invalid_mask
    if np.any(invalid_bits):
        bad = int(np.flatnonzero(invalid_bits)[0])
        raise ValueError(
            f"{h5_path}: exam_lead_mask[{bad}]={int(masks[bad])} sets bit outside {num_graph_leads} leads"
        )
    scales = f["exam_scale"][:]
    if not bool(np.all(np.isfinite(scales) & (scales > 0.0))):
        bad = int(np.flatnonzero(~(np.isfinite(scales) & (scales > 0.0)))[0])
        raise ValueError(
            f"{h5_path}: exam_scale[{bad}]={float(scales[bad])} is not positive finite"
        )


def _check_compact_exams(h5_path: Path, lo: int, hi: int, num_graph_leads: int) -> None:
    if lo >= hi:
        return
    with h5py.File(h5_path, "r") as f:
        b_ptr = f["exam_beat_ptr"][lo : hi + 1]
        g_ptr = f["exam_graph_ptr"][lo : hi + 1]
        n_ptr = f["exam_node_ptr"][lo : hi + 1]
        violation = compact_block_violation(
            beats_per_exam=np.diff(b_ptr),
            graphs_per_exam=np.diff(g_ptr),
            nodes_per_exam=np.diff(n_ptr),
            exam_scale=f["exam_scale"][lo:hi],
            exam_lead_mask=f["exam_lead_mask"][lo:hi],
            exam_lead_polarity=f["exam_lead_polarity"][lo:hi],
            exam_n_edges=f["exam_n_edges"][lo:hi],
            beat_start=f["beat_start"][int(b_ptr[0]) : int(b_ptr[-1])],
            beat_end=f["beat_end"][int(b_ptr[0]) : int(b_ptr[-1])],
            beat_rpeak=f["beat_rpeak"][int(b_ptr[0]) : int(b_ptr[-1])],
            graph_n_nodes=f["graph_n_nodes"][int(g_ptr[0]) : int(g_ptr[-1])],
            node_t_sample=f["node_t_sample"][int(n_ptr[0]) : int(n_ptr[-1])],
            node_y_q=f["node_y_q"][int(n_ptr[0]) : int(n_ptr[-1])],
            num_graph_leads=num_graph_leads,
        )
    if violation is not None:
        raise GraphQAError(f"exam {lo + violation[0]}: {violation[1]}")


def compact_block_violation(
    *,
    beats_per_exam: np.ndarray,
    graphs_per_exam: np.ndarray,
    nodes_per_exam: np.ndarray,
    exam_scale: np.ndarray,
    exam_lead_mask: np.ndarray,
    exam_lead_polarity: np.ndarray,
    exam_n_edges: np.ndarray,
    beat_start: np.ndarray,
    beat_end: np.ndarray,
    beat_rpeak: np.ndarray,
    graph_n_nodes: np.ndarray,
    node_t_sample: np.ndarray,
    node_y_q: np.ndarray,
    num_graph_leads: int,
) -> tuple[int, str] | None:
    """Return the first exam (0-based in this block) violating compact_nodes_v2 invariants."""
    n_exams = beats_per_exam.size
    if n_exams == 0:
        return None
    if (bad := _first(beats_per_exam > 0, None)) is not None:
        return bad, "exam has zero beats"
    if (bad := _first(np.isfinite(exam_scale) & (exam_scale > 0.0), None)) is not None:
        return bad, "exam_scale is not positive finite"
    invalid_mask = np.uint16(0xFFFF ^ ((1 << num_graph_leads) - 1))
    invalid_mask_bits = exam_lead_mask & invalid_mask
    if (bad := _first(invalid_mask_bits == 0, None)) is not None:
        return bad, "exam_lead_mask has bits outside graph_leads"
    n_valid_leads = popcount_u16(exam_lead_mask)
    if (bad := _first(n_valid_leads > 0, None)) is not None:
        return bad, "exam_lead_mask has zero active leads"
    if (bad := _first(graphs_per_exam == n_valid_leads * beats_per_exam, None)) is not None:
        return bad, "graphs_per_exam differs from popcount(exam_lead_mask) * beats_per_exam"
    for bit in range(num_graph_leads):
        active = ((exam_lead_mask >> bit) & 1) == 1
        pol_col = exam_lead_polarity[:, bit]
        ok = np.where(active, (pol_col == 1) | (pol_col == -1), pol_col == 0)
        if (bad := _first(ok, None)) is not None:
            return bad, f"exam_lead_polarity mismatch with exam_lead_mask at lead position {bit}"

    beat_ptr = np.concatenate([[0], np.cumsum(beats_per_exam, dtype=np.int64)])
    graph_ptr = np.concatenate([[0], np.cumsum(graphs_per_exam, dtype=np.int64)])
    node_ptr_exam = np.concatenate([[0], np.cumsum(nodes_per_exam, dtype=np.int64)])
    if int(beat_ptr[-1]) != beat_start.size:
        return 0, "beat array length disagrees with beats_per_exam"
    if int(graph_ptr[-1]) != graph_n_nodes.size:
        return 0, "graph_n_nodes length disagrees with graphs_per_exam"
    if int(node_ptr_exam[-1]) != node_t_sample.size or node_t_sample.size != node_y_q.size:
        return 0, "node array length disagrees with nodes_per_exam"

    if (bad := _first(beat_start[beat_ptr[:-1]] == 0, None)) is not None:
        return bad, "first beat of exam does not start at sample 0"
    if (bad := _first((beat_start <= beat_rpeak) & (beat_rpeak <= beat_end), beat_ptr)) is not None:
        return bad, "beat_rpeak is outside [beat_start, beat_end]"
    beat_spans = beat_end.astype(np.int64) - beat_start.astype(np.int64)
    if (
        bad := _first((beat_spans >= 1) & (beat_spans <= MAX_COMPACT_BEAT_SPAN), beat_ptr)
    ) is not None:
        return bad, "beat span outside [1, 65535]"
    if beat_rpeak.size > 1:
        within_exam_b = np.ones(beat_rpeak.size - 1, dtype=bool)
        within_exam_b[beat_ptr[1:-1] - 1] = False
        if (
            bad := _first((beat_rpeak[1:] > beat_rpeak[:-1]) | ~within_exam_b, beat_ptr)
        ) is not None:
            return bad, "beat_rpeak does not strictly increase within exam"
        if (
            bad := _first(
                (beat_start[1:].astype(np.int64) == beat_end[:-1].astype(np.int64) + 1)
                | ~within_exam_b,
                beat_ptr,
            )
        ) is not None:
            return bad, "beats are not gapless within exam (beat_start[b+1] != beat_end[b] + 1)"

    if (
        bad := _first(
            (graph_n_nodes >= 2) & (graph_n_nodes <= MAX_COMPACT_NODES_PER_GRAPH), graph_ptr
        )
    ) is not None:
        return bad, f"graph_n_nodes outside [2, {MAX_COMPACT_NODES_PER_GRAPH}]"
    graph_node_ptr = np.concatenate([[0], np.cumsum(graph_n_nodes, dtype=np.int64)])
    if not np.array_equal(graph_node_ptr[graph_ptr], node_ptr_exam):
        bad = int(np.flatnonzero(graph_node_ptr[graph_ptr] != node_ptr_exam)[0]) - 1
        return max(bad, 0), "nodes_per_exam differs from sum(graph_n_nodes)"

    beat_r_locs = beat_rpeak.astype(np.int64) - beat_start.astype(np.int64)
    graph_spans = np.empty(graph_n_nodes.size, dtype=np.int64)
    graph_r_locs = np.empty(graph_n_nodes.size, dtype=np.int64)
    for e_i in range(n_exams):
        b0, b1 = int(beat_ptr[e_i]), int(beat_ptr[e_i + 1])
        g0, g1 = int(graph_ptr[e_i]), int(graph_ptr[e_i + 1])
        n_l = int(n_valid_leads[e_i])
        graph_spans[g0:g1] = np.tile(beat_spans[b0:b1], n_l)
        graph_r_locs[g0:g1] = np.tile(beat_r_locs[b0:b1], n_l)
    node_max_t = np.repeat(graph_spans, graph_n_nodes)
    if (bad := _first(node_t_sample.astype(np.int64) <= node_max_t, node_ptr_exam)) is not None:
        return bad, "node_t_sample exceeds beat span (beat_end - beat_start)"
    if node_t_sample.size > 1:
        within_g = np.ones(node_t_sample.size - 1, dtype=bool)
        within_g[graph_node_ptr[1:-1] - 1] = False
        t_diff_ok = (
            node_t_sample[1:].astype(np.int64) > node_t_sample[:-1].astype(np.int64)
        ) | ~within_g
        if (bad := _first(t_diff_ok, node_ptr_exam)) is not None:
            return bad, "node_t_sample does not strictly increase within graph"

    bad_anchor_g = int(
        verify_compact_anchors(node_t_sample, graph_node_ptr, graph_spans, graph_r_locs)
    )
    if bad_anchor_g >= 0:
        bad_exam = int(np.searchsorted(graph_ptr, bad_anchor_g, side="right")) - 1
        return bad_exam, "graph is missing start (0), end (beat_span), or R-peak anchor timestamp"

    if (bad := _first(node_y_q >= -32767, node_ptr_exam)) is not None:
        return bad, "node_y_q equals -32768 (outside symmetric [-32767, 32767])"

    recomputed_graph_edges = nvg_time_int_count_batch(node_t_sample, node_y_q, graph_node_ptr)
    edge_prefix = np.concatenate([[0], np.cumsum(recomputed_graph_edges, dtype=np.int64)])
    recomputed_exam_edges = edge_prefix[graph_ptr[1:]] - edge_prefix[graph_ptr[:-1]]
    if (bad := _first(recomputed_exam_edges == exam_n_edges.astype(np.int64), None)) is not None:
        return bad, "exam_n_edges disagrees with exact int64 time-space NVG edge count"
    return None


def _check_graphs(h5_path: Path, lo: int, hi: int, sampling_rate: int) -> None:
    with h5py.File(h5_path, "r") as f:
        node_ptr = f["graph_node_ptr"][lo : hi + 1]
        edge_ptr = f["graph_edge_ptr"][lo : hi + 1]
        n_lo, n_hi = int(node_ptr[0]), int(node_ptr[-1])
        violation = graph_violation(
            node_counts=np.diff(node_ptr),
            edge_counts=np.diff(edge_ptr),
            reduced_num_nodes=f["graph_reduced_num_nodes"][lo:hi],
            start_sample=f["graph_start_sample"][lo:hi],
            node_original_sample=f["node_original_sample"][n_lo:n_hi],
            node_t=f["node_t"][n_lo:n_hi],
            node_x=f["node_x"][n_lo:n_hi],
            edge_index=f["edge_index"][:, int(edge_ptr[0]) : int(edge_ptr[-1])],
            sampling_rate=sampling_rate,
        )
    if violation is not None:
        raise GraphQAError(f"graph {lo + violation[0]}: {violation[1]}")


def graph_violation(
    *,
    node_counts: np.ndarray,
    edge_counts: np.ndarray,
    reduced_num_nodes: np.ndarray,
    start_sample: np.ndarray,
    node_original_sample: np.ndarray,
    node_t: np.ndarray,
    node_x: np.ndarray,
    edge_index: np.ndarray,
    sampling_rate: int,
) -> tuple[int, str] | None:
    """Return the first graph (0-based in these arrays) that breaks a per-graph check, and why.

    The arrays hold consecutive graphs: their node and edge counts, their
    graph rows, and their node and edge rows.
    """
    node_ptr = np.concatenate([[0], np.cumsum(node_counts)])
    edge_ptr = np.concatenate([[0], np.cumsum(edge_counts)])
    if (bad := _first(node_counts > 0, None)) is not None:
        return bad, "graph_node_ptr does not strictly increase"
    if (bad := _first(edge_counts >= 0, None)) is not None:
        return bad, "graph_edge_ptr decreases"
    if (bad := _first(reduced_num_nodes == node_counts, None)) is not None:
        return bad, "graph_reduced_num_nodes differs from diff(graph_node_ptr)"
    expected_t = (node_original_sample - np.repeat(start_sample, node_counts)) / sampling_rate
    if (bad := _first(np.abs(node_t - expected_t) <= NODE_T_TOLERANCE, node_ptr)) is not None:
        return (
            bad,
            "node_t differs from (node_original_sample - graph_start_sample) / sampling_rate",
        )
    within_graph = np.ones(node_t.size - 1, dtype=bool)
    within_graph[node_ptr[1:-1] - 1] = False
    if (bad := _first((np.diff(node_t) > 0) | ~within_graph, node_ptr)) is not None:
        return bad, "node_t does not strictly increase"
    if (bad := _first(np.isfinite(node_x).all(axis=1), node_ptr)) is not None:
        return bad, "node_x is not finite"
    src, dst = edge_index
    local_nodes = np.repeat(node_counts, edge_counts)
    if (bad := _first((src >= 0) & (src < dst) & (dst < local_nodes), edge_ptr)) is not None:
        return bad, "edge_index is not graph-local with src < dst"
    return None


def _first(ok: np.ndarray, ptr: np.ndarray | None) -> int | None:
    bad = np.flatnonzero(~ok)
    if bad.size == 0:
        return None
    position = int(bad[0])
    if ptr is not None:
        position = int(np.searchsorted(ptr, position, side="right")) - 1
    return position
