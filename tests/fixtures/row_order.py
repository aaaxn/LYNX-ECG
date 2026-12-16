from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np

_GRAPH_LAYOUT = {"graph_node_ptr", "graph_edge_ptr", "graph_exam_index"}


def _concat_ranges(starts: np.ndarray, ends: np.ndarray) -> np.ndarray:
    return np.concatenate(
        [np.arange(a, b, dtype=np.int64) for a, b in zip(starts, ends, strict=True)]
    )


def write_permuted_hdf5(src: Path, dst: Path, order: np.ndarray) -> Path:
    """Copy the graph HDF5 ``src`` to ``dst`` with exam ``order[i]`` of ``src`` as exam ``i``.

    A dataset that the copy does not know raises ``ValueError``.
    """
    with h5py.File(src, "r") as h5_in, h5py.File(dst, "w") as h5_out:
        h5_out.attrs.update(h5_in.attrs)
        n_exams = h5_in["exam_id"].shape[0]
        node_ptr = h5_in["graph_node_ptr"][:]
        edge_ptr = h5_in["graph_edge_ptr"][:]
        exam_start = np.searchsorted(h5_in["graph_exam_index"][:], np.arange(n_exams + 1))
        graphs = _concat_ranges(exam_start[order], exam_start[order + 1])
        nodes = _concat_ranges(node_ptr[graphs], node_ptr[graphs + 1])
        edges = _concat_ranges(edge_ptr[graphs], edge_ptr[graphs + 1])
        layout = {
            "graph_node_ptr": np.concatenate(([0], np.cumsum(np.diff(node_ptr)[graphs]))),
            "graph_edge_ptr": np.concatenate(([0], np.cumsum(np.diff(edge_ptr)[graphs]))),
            "graph_exam_index": np.repeat(np.arange(n_exams), np.diff(exam_start)[order]),
        }
        for name, dataset in h5_in.items():
            if name in _GRAPH_LAYOUT:
                data = layout[name]
            elif name.startswith("exam_"):
                data = dataset[:][order]
            elif name.startswith("graph_"):
                data = dataset[:][graphs]
            elif name.startswith("node_"):
                data = dataset[:][nodes]
            elif name == "edge_index":
                data = dataset[:][:, edges]
            else:
                raise ValueError(f"{src}: no row rule for dataset {name!r}")
            h5_out.create_dataset(
                name, data=np.asarray(data, dtype=dataset.dtype), dtype=dataset.dtype
            )
    return dst
