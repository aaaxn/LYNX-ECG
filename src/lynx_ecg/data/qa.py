"""Dataset QA checks for built LYNX-ECG HDF5 files."""

from __future__ import annotations

import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from dataclasses import fields
from itertools import repeat
from pathlib import Path

import h5py
import numpy as np

from lynx_ecg.data.records import GraphExamBatch
from lynx_ecg.data.reduction import MAX_GRAPH_NODES, verify_beat_anchors
from lynx_ecg.data.rpeaks import MAX_BEAT_SPAN
from lynx_ecg.data.schema import count_active_leads, decode_vlen_str, require_dataset_contract
from lynx_ecg.data.visibility import visibility_edge_counts

NODES_PER_TASK = 1 << 22


class GraphQAError(ValueError):
    pass


def _cumsum0(arr: np.ndarray) -> np.ndarray:
    return np.concatenate(([0], np.cumsum(arr, dtype=np.int64)))


def validate_dataset(h5_path: Path, *, workers: int = 1, per_graph: bool = True) -> None:
    """Raise ``ValueError`` on the first dataset contract violation."""
    with h5py.File(h5_path, "r") as f:
        config = require_dataset_contract(f, h5_path)
        num_leads = len(config.graph_leads)
        exam_ids, counts = np.unique(f["exam_id"][:], return_counts=True)
        if np.any(counts > 1):
            dup = decode_vlen_str(exam_ids[np.argmax(counts > 1)])
            raise ValueError(f"exam_id {dup!r} appears more than once")
        for ptr_name in ("exam_beat_ptr", "exam_graph_ptr", "exam_node_ptr"):
            if np.any(diff := np.diff(f[ptr_name][:]) <= 0):
                idx = int(np.flatnonzero(diff)[0])
                raise ValueError(f"{h5_path}: {ptr_name} does not strictly increase at exam {idx}")
        n_exams, n_nodes = int(f["exam_id"].shape[0]), int(f["node_t_sample"].shape[0])

    if not per_graph or n_exams == 0:
        return
    n_tasks = min(n_exams, max(-(-n_nodes // NODES_PER_TASK), 4 * workers))
    bounds = np.linspace(0, n_exams, n_tasks + 1, dtype=np.int64).tolist()
    args = (repeat(h5_path), bounds[:-1], bounds[1:], repeat(num_leads))
    if workers == 1:
        list(map(_check_exam_range, *args))
    else:
        with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            list(pool.map(_check_exam_range, *args))


def _check_exam_range(h5_path: Path, lo: int, hi: int, num_graph_leads: int) -> None:
    with h5py.File(h5_path, "r") as f:
        ptrs = {k: f[f"exam_{k}_ptr"][lo : hi + 1] for k in ("beat", "graph", "node")}
        rows = {k: slice(int(ptr[0]), int(ptr[-1])) for k, ptr in ptrs.items()} | {
            "exam": slice(lo, hi)
        }
        tables = {
            field.name: f[field.name][rows[field.name.split("_")[0]]]
            for field in fields(GraphExamBatch)
            if not field.name.endswith("_per_exam")
        }
        counts = {f"{k}s_per_exam": np.diff(ptr) for k, ptr in ptrs.items()}
        batch = GraphExamBatch(**tables, **counts)
    if (violation := exam_batch_violation(batch, num_graph_leads)) is not None:
        raise GraphQAError(f"exam {lo + violation[0]}: {violation[1]}")


def _first_bad(ok: np.ndarray, ptr: np.ndarray | None = None) -> int | None:
    bad = np.flatnonzero(~ok)
    if bad.size == 0:
        return None
    pos = int(bad[0])
    return int(np.searchsorted(ptr, pos, side="right")) - 1 if ptr is not None else pos


def _within_group(size: int, ptr: np.ndarray) -> np.ndarray:
    mask = np.ones(size - 1, dtype=bool)
    mask[ptr[1:-1] - 1] = False
    return mask


def exam_batch_violation(batch: GraphExamBatch, num_graph_leads: int) -> tuple[int, str] | None:
    """Return ``(exam_index, message)`` for the first exam violating storage invariants."""
    n_exams = batch.beats_per_exam.size
    if n_exams == 0:
        return None
    inv_mask = np.uint16(0xFFFF ^ ((1 << num_graph_leads) - 1))
    n_leads = count_active_leads(batch.exam_lead_mask)
    bits = np.arange(num_graph_leads, dtype=np.uint16)
    active = ((batch.exam_lead_mask[:, None] >> bits) & 1) == 1
    pol = batch.exam_lead_polarity
    pol_ok = np.all(np.where(active, (pol == 1) | (pol == -1), pol == 0), axis=1)
    scale_ok = np.isfinite(batch.exam_scale) & (batch.exam_scale > 0.0)
    mask_msg = f"exam_lead_mask sets bit outside {num_graph_leads} leads"
    for ok, msg in (
        (batch.beats_per_exam > 0, "exam has zero beats"),
        (scale_ok, "exam_scale is not positive finite"),
        ((batch.exam_lead_mask & inv_mask) == 0, mask_msg),
        (n_leads > 0, "exam_lead_mask has zero active leads"),
        (batch.graphs_per_exam == n_leads * batch.beats_per_exam, "graphs_per_exam mismatch"),
        (pol_ok, "exam_lead_polarity mismatch"),
    ):
        if (bad := _first_bad(ok)) is not None:
            return bad, msg

    b_ptr, g_ptr, n_ptr = (
        _cumsum0(batch.beats_per_exam),
        _cumsum0(batch.graphs_per_exam),
        _cumsum0(batch.nodes_per_exam),
    )
    sizes = (batch.beat_start.size, batch.graph_n_nodes.size, batch.node_t_sample.size)
    if (int(b_ptr[-1]), int(g_ptr[-1]), int(n_ptr[-1])) != sizes or sizes[2] != batch.node_y_q.size:
        return 0, "packed array lengths disagree with per-exam counts"

    b_s, b_e, b_r = (
        a.astype(np.int64) for a in (batch.beat_start, batch.beat_end, batch.beat_rpeak)
    )
    b_spans, gn = b_e - b_s, batch.graph_n_nodes
    checks: list[tuple[np.ndarray, np.ndarray | None, str]] = [
        (b_s[b_ptr[:-1]] == 0, None, "first beat does not start at sample 0"),
        ((b_s <= b_r) & (b_r <= b_e), b_ptr, "beat_rpeak is outside"),
        ((b_spans >= 1) & (b_spans <= MAX_BEAT_SPAN), b_ptr, "beat span overflow"),
        ((gn >= 2) & (gn <= MAX_GRAPH_NODES), g_ptr, "graph_n_nodes out of range"),
        (batch.node_y_q >= -32767, n_ptr, "node_y_q equals -32768"),
    ]
    if b_r.size > 1:
        wb = _within_group(b_r.size, b_ptr)
        checks += [
            ((b_r[1:] > b_r[:-1]) | ~wb, b_ptr, "beat_rpeak order"),
            ((b_s[1:] == b_e[:-1] + 1) | ~wb, b_ptr, "beats are not gapless"),
        ]
    for ok, ptr, msg in checks:
        if (bad := _first_bad(ok, ptr)) is not None:
            return bad, msg

    gn_ptr = _cumsum0(gn)
    if not np.array_equal(gn_ptr[g_ptr], n_ptr):
        pos = int(np.flatnonzero(gn_ptr[g_ptr] != n_ptr)[0])
        return max(pos - 1, 0), "nodes_per_exam mismatch"

    def _tile(arr: np.ndarray) -> np.ndarray:
        return np.concatenate(
            [np.tile(arr[b_ptr[i] : b_ptr[i + 1]], int(n_leads[i])) for i in range(n_exams)]
        )

    g_spans, g_rlocs = _tile(b_spans), _tile(b_r - b_s)
    t_i64 = batch.node_t_sample.astype(np.int64)
    if (bad := _first_bad(t_i64 <= np.repeat(g_spans, gn), n_ptr)) is not None:
        return bad, "node_t_sample exceeds beat span"
    if t_i64.size > 1:
        wg = _within_group(t_i64.size, gn_ptr)
        if (bad := _first_bad((t_i64[1:] > t_i64[:-1]) | ~wg, n_ptr)) is not None:
            return bad, "node_t_sample does not strictly increase"
    bad_g = int(verify_beat_anchors(batch.node_t_sample, gn_ptr, g_spans, g_rlocs))
    if bad_g >= 0:
        return int(np.searchsorted(g_ptr, bad_g, side="right")) - 1, "graph missing anchor"
    e_ptr = _cumsum0(visibility_edge_counts(batch.node_t_sample, batch.node_y_q, gn_ptr))
    e_ok = e_ptr[g_ptr[1:]] - e_ptr[g_ptr[:-1]] == batch.exam_n_edges.astype(np.int64)
    if (bad := _first_bad(e_ok)) is not None:
        return bad, "exam_n_edges disagrees with exact int64 NVG edge count"
    return None
