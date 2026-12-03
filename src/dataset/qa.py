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

The per-graph checks run in ``workers`` processes over disjoint graph ranges.
The first violation raises ``ValueError`` and names the graph.
"""

from __future__ import annotations

import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from pathlib import Path

import h5py
import numpy as np

from dataset.schema import (
    DATASET_SPECS,
    decode_vlen_str,
    graph_exam_boundaries,
    require_dataset_contract,
)

NODES_PER_TASK = 1 << 22

# node_t is float32 seconds; one float32 step at 20 s is about 2e-6.
NODE_T_TOLERANCE = 1e-5


def validate_dataset(h5_path: Path, *, workers: int = 1) -> None:
    """Raise ``ValueError`` on the first contract violation in ``h5_path``."""
    with h5py.File(h5_path, "r") as f:
        require_dataset_contract(f, h5_path)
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


def _check_graphs(h5_path: Path, lo: int, hi: int, sampling_rate: int) -> None:
    with h5py.File(h5_path, "r") as f:
        node_ptr = f["graph_node_ptr"][lo : hi + 1]
        edge_ptr = f["graph_edge_ptr"][lo : hi + 1]
        node_counts = np.diff(node_ptr)
        edge_counts = np.diff(edge_ptr)
        _require(node_counts > 0, lo, None, "graph_node_ptr does not strictly increase")
        _require(edge_counts >= 0, lo, None, "graph_edge_ptr decreases")
        _require(
            f["graph_reduced_num_nodes"][lo:hi] == node_counts,
            lo,
            None,
            "graph_reduced_num_nodes differs from diff(graph_node_ptr)",
        )

        n_lo, n_hi = int(node_ptr[0]), int(node_ptr[-1])
        start = f["graph_start_sample"][lo:hi]
        original = f["node_original_sample"][n_lo:n_hi]
        node_t = f["node_t"][n_lo:n_hi]
        expected_t = (original - np.repeat(start, node_counts)) / sampling_rate
        _require(
            np.abs(node_t - expected_t) <= NODE_T_TOLERANCE,
            lo,
            node_ptr,
            "node_t differs from (node_original_sample - graph_start_sample) / sampling_rate",
        )
        within_graph = np.ones(node_t.size - 1, dtype=bool)
        within_graph[node_ptr[1:-1] - n_lo - 1] = False
        _require(
            (np.diff(node_t) > 0) | ~within_graph, lo, node_ptr, "node_t does not strictly increase"
        )
        _require(
            np.isfinite(f["node_x"][n_lo:n_hi]).all(axis=1), lo, node_ptr, "node_x is not finite"
        )

        src, dst = f["edge_index"][:, int(edge_ptr[0]) : int(edge_ptr[-1])]
        local_nodes = np.repeat(node_counts, edge_counts)
        _require(
            (src >= 0) & (src < dst) & (dst < local_nodes),
            lo,
            edge_ptr,
            "edge_index is not graph-local with src < dst",
        )


def _require(ok: np.ndarray, lo: int, ptr: np.ndarray | None, message: str) -> None:
    """Raise for the graph that owns the first false entry of ``ok``.

    ``ok`` holds one entry per graph when ``ptr`` is None, else one entry per
    node or edge that ``ptr`` maps to graphs.
    """
    bad = np.flatnonzero(~ok)
    if bad.size == 0:
        return
    position = int(bad[0])
    if ptr is not None:
        position = int(np.searchsorted(ptr - ptr[0], position, side="right")) - 1
    raise ValueError(f"graph {lo + position}: {message}")
