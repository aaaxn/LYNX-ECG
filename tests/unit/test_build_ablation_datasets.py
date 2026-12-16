from __future__ import annotations

from pathlib import Path

import build_ablation_datasets as mod
import h5py
import numpy as np
import pytest

from dataset.loaders import ExamSample

pytestmark = pytest.mark.unit


def _synthetic_exam(exam_id: str, fs: int = 300, seconds: float = 8.0) -> ExamSample:
    n = int(fs * seconds)
    t = np.arange(n, dtype=np.float64) / fs
    base = np.zeros(n, dtype=np.float64)
    for center in np.arange(0.6, seconds - 0.5, 0.85):
        base += 0.12 * np.exp(-0.5 * ((t - (center - 0.16)) / 0.025) ** 2)
        base -= 0.15 * np.exp(-0.5 * ((t - (center - 0.03)) / 0.008) ** 2)
        base += 1.20 * np.exp(-0.5 * ((t - center) / 0.012) ** 2)
        base -= 0.25 * np.exp(-0.5 * ((t - (center + 0.03)) / 0.010) ** 2)
        base += 0.30 * np.exp(-0.5 * ((t - (center + 0.24)) / 0.045) ** 2)
    scales = np.array([1.0, 1.1, 0.4, -0.9, 0.5, 0.8, -0.6, -0.3, 0.4, 0.9, 1.0, 0.8])
    signal = (scales[:, None] * base[None, :]).astype(np.float32)
    return ExamSample(
        exam_id=exam_id,
        patient_id=f"p_{exam_id}",
        strat_fold=1,
        signal=signal,
        sampling_rate=fs,
        labels=np.array([0, 1, 0, 0, 0, 0], dtype=np.uint8),
        label_names=("1dAVb", "RBBB", "LBBB", "SB", "AF", "ST"),
        label_taxonomy="code100_6class",
    )


def test_ablation_dataset_builds_all_three_methods_with_valid_graphs_and_size_order(
    tmp_path: Path,
) -> None:
    samples = [_synthetic_exam(f"ex_{i}") for i in range(3)]
    stats = {}

    for method in ("turning_points", "uniform", "all_points"):
        out = tmp_path / f"{method}.h5"
        info = mod.build_ablation_dataset(
            samples,
            out,
            method=method,
            resample_to_hz=300,
            uniform_k=30,
            max_gap_ms=80.0,
            compression="lzf",
        )
        stats[method] = info
        assert info["num_exams"] == 3
        assert info["num_graphs"] > 0
        assert info["num_nodes"] > 0
        assert info["num_edges"] > 0

        with h5py.File(out, "r") as f:
            assert f.attrs["storage_format"] == "stored_edges_ablation"
            assert f.attrs["node_reduction_method"] == method
            node_ptr = f["graph_node_ptr"][:]
            edge_ptr = f["graph_edge_ptr"][:]
            edges = f["edge_index"][:]
            assert node_ptr[-1] == info["num_nodes"]
            assert edge_ptr[-1] == info["num_edges"]
            assert np.all(edges[:, 0] < edges[:, 1])
            for g in range(min(12, info["num_graphs"])):
                k = int(node_ptr[g + 1] - node_ptr[g])
                ge = edges[edge_ptr[g] : edge_ptr[g + 1]]
                assert ge.size > 0
                assert int(ge.max()) < k
                if method == "uniform":
                    assert k == 30

    assert stats["uniform"]["num_nodes"] < stats["all_points"]["num_nodes"]
    assert stats["turning_points"]["num_nodes"] < stats["all_points"]["num_nodes"]
    assert stats["uniform"]["bytes"] < stats["all_points"]["bytes"]
    assert stats["turning_points"]["bytes"] < stats["all_points"]["bytes"]
