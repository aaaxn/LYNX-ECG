from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np

_PTR_LAYOUT = ("exam_beat_ptr", "exam_graph_ptr", "exam_node_ptr")


def _concat_ranges(starts: np.ndarray, ends: np.ndarray) -> np.ndarray:
    return np.concatenate(
        [np.arange(a, b, dtype=np.int64) for a, b in zip(starts, ends, strict=True)]
    )


def write_permuted_hdf5(src: Path, dst: Path, order: np.ndarray) -> Path:
    """Copy compact_nodes_v2 ``src`` to ``dst`` with exam ``order[i]`` as exam ``i``."""
    with h5py.File(src, "r") as h5_in, h5py.File(dst, "w") as h5_out:
        h5_out.attrs.update(h5_in.attrs)
        beat_ptr = h5_in["exam_beat_ptr"][:]
        graph_ptr = h5_in["exam_graph_ptr"][:]
        node_ptr = h5_in["exam_node_ptr"][:]
        beats = _concat_ranges(beat_ptr[order], beat_ptr[order + 1])
        graphs = _concat_ranges(graph_ptr[order], graph_ptr[order + 1])
        nodes = _concat_ranges(node_ptr[order], node_ptr[order + 1])
        layout = {
            "exam_beat_ptr": np.concatenate(([0], np.cumsum(np.diff(beat_ptr)[order]))),
            "exam_graph_ptr": np.concatenate(([0], np.cumsum(np.diff(graph_ptr)[order]))),
            "exam_node_ptr": np.concatenate(([0], np.cumsum(np.diff(node_ptr)[order]))),
        }
        for name, dataset in h5_in.items():
            if name in _PTR_LAYOUT:
                data = layout[name]
            elif name.startswith("exam_"):
                data = dataset[:][order]
            elif name.startswith("beat_"):
                data = dataset[:][beats]
            elif name.startswith("graph_"):
                data = dataset[:][graphs]
            elif name.startswith("node_"):
                data = dataset[:][nodes]
            else:
                raise ValueError(f"{src}: no row rule for dataset {name!r}")
            h5_out.create_dataset(
                name, data=np.asarray(data, dtype=dataset.dtype), dtype=dataset.dtype
            )
    return dst
