from __future__ import annotations

from pathlib import Path

import build_ablation_datasets as mod
import h5py
import numpy as np
import pytest

from lynx_ecg.data.sources import CODE_6CLASS_LABEL_NAMES, ExamSample
from tests.fixtures.synthetic_ecg import synthetic_ecg

pytestmark = pytest.mark.unit


def test_ablation_dataset_builds_all_three_methods_with_valid_graphs_and_size_order(
    tmp_path: Path,
) -> None:
    samples = [
        ExamSample(
            f"ex_{i}",
            f"p_{i}",
            1,
            np.array([0, 1, 0, 0, 0, 0], np.uint8),
            CODE_6CLASS_LABEL_NAMES,
            "code100_6class",
            synthetic_ecg(seed=i),
            300,
        )
        for i in range(3)
    ]
    stats = {}
    for method in ("turning_points", "uniform", "all_points"):
        out = tmp_path / f"{method}.h5"
        info = mod.build_ablation_dataset(samples, out, method=method)
        stats[method] = info
        assert info["num_exams"] == 3 and info["num_graphs"] > 0 and info["num_edges"] > 0
        with h5py.File(out, "r") as f:
            assert f.attrs["storage_format"] == "stored_edges_ablation"
            assert f.attrs["node_reduction_method"] == method
            np_, ep, edges = f["graph_node_ptr"][:], f["graph_edge_ptr"][:], f["edge_index"][:]
            assert np_[-1] == info["num_nodes"] and ep[-1] == info["num_edges"]
            assert np.all(edges[:, 0] < edges[:, 1])
            for g in range(min(12, info["num_graphs"])):
                k = int(np_[g + 1] - np_[g])
                ge = edges[ep[g] : ep[g + 1]]
                assert ge.size > 0 and int(ge.max()) < k and (method != "uniform" or k == 30)
    for m in ("uniform", "turning_points"):
        assert stats[m]["num_nodes"] < stats["all_points"]["num_nodes"]
        assert stats[m]["bytes"] < stats["all_points"]["bytes"]
