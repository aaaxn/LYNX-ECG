from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import h5py
import numpy as np
import pytest
import torch
import torch.nn as nn
from torch_geometric.data import Data

from training.efficiency import (
    compute_reduction_stats_from_arrays,
    count_parameters,
    graph_reduction_stats,
    measure_flops,
    measure_latency,
)

pytestmark = pytest.mark.unit


def test_count_parameters_and_reduction_stats() -> None:
    net = nn.Sequential(nn.Sequential(nn.Linear(4, 4)), nn.Linear(4, 2))
    counts = count_parameters(net)
    assert (
        counts["submodules"]["0"] == 20
        and counts["submodules"]["1"] == 10
        and counts["total"] == 30
    )

    stats = compute_reduction_stats_from_arrays(
        np.array([100, 200, 150], dtype=np.int64),
        np.array([10, 20, 15], dtype=np.int64),
        np.array([4, 8, 6], dtype=np.int64),
        np.array([2, 1], dtype=np.int64),
        400,
        300,
    )
    assert stats["n_graphs"] == 3 and stats["n_exams"] == 2
    assert stats["source_sampling_rate_hz"] == 400 and stats["target_sampling_rate_hz"] == 300
    assert stats["retained_fraction_resampled"]["mean"] == pytest.approx(0.10)
    assert stats["reduction_fraction_resampled"]["mean"] == pytest.approx(0.90)
    assert stats["retained_fraction_native"]["mean"] == pytest.approx(0.075)
    assert stats["edges_per_beat"]["mean"] == pytest.approx(6.0)
    assert stats["nodes_per_exam"]["mean"] == pytest.approx(22.5)
    assert stats["edges_per_exam"]["mean"] == pytest.approx(9.0)


@pytest.mark.parametrize(
    ("attrs", "message"),
    [
        ({"sampling_rate": 300}, "source_sampling_rate"),
        ({"source_sampling_rate": 400}, "sampling_rate"),
        ({"source_sampling_rate": 0, "sampling_rate": 300}, "positive integers"),
        ({"source_sampling_rate": 400, "sampling_rate": np.inf}, "positive integers"),
    ],
)
def test_graph_reduction_stats_rejects_missing_or_invalid_sampling_rates(
    tmp_path, attrs, message
) -> None:
    path = tmp_path / "graphs.h5"
    with h5py.File(path, "w") as h5:
        h5.create_dataset("graph_original_num_nodes", data=np.array([10]))
        h5.create_dataset("graph_reduced_num_nodes", data=np.array([5]))
        h5.create_dataset("graph_edge_ptr", data=np.array([0, 2]))
        for name, value in attrs.items():
            h5.attrs[name] = value
    ds = SimpleNamespace(
        h5_path=path,
        exam_indices=np.array([0]),
        exam_to_graph_start=np.array([0]),
        exam_to_graph_end=np.array([1]),
    )
    with pytest.raises(ValueError, match=message):
        graph_reduction_stats(ds)


class _SyntheticDataset:
    def __init__(self, size: int = 5, n_nodes_base: int = 4) -> None:
        self._size, self._n_nodes_base = size, n_nodes_base

    def __len__(self) -> int:
        return self._size

    def __getitem__(self, idx: int) -> Data:
        n_nodes = self._n_nodes_base + idx
        n_edges = max(1, n_nodes - 1)
        return Data(
            x=torch.arange(n_nodes * 2, dtype=torch.float32).view(n_nodes, 2) + 100.0 * idx,
            edge_index=torch.zeros(2, n_edges, dtype=torch.long),
            edge_attr=torch.zeros(n_edges, 2),
            subgraph_node_batch=torch.zeros(n_nodes, dtype=torch.long),
            subgraph_lead=torch.zeros(1, dtype=torch.long),
            subgraph_exam=torch.zeros(1, dtype=torch.long),
            node_rpeak_t=torch.zeros(n_nodes),
            beat_feat=torch.zeros(1, 9),
            beat_rpeak_t=torch.zeros(1),
        )


class _DummyForwardModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(2, 1)

    def forward(self, x: torch.Tensor, **_kwargs: Any) -> Any:
        return self.linear(x).sum()


def test_measure_latency_and_flops_smoke() -> None:
    model, ds = _DummyForwardModel(), _SyntheticDataset()
    lat = measure_latency(model, ds, torch.device("cpu"), n_exams=3, warmup=1)
    assert lat["n_exams_measured"] == 3 and lat["warmup"] == 1
    assert lat["throughput_exams_per_s"] == pytest.approx(1000.0 / lat["mean_ms"])
    flops = measure_flops(model, ds, n_exams=2)
    assert flops["n_exams_measured"] == 2 and flops["mean_flops"] == pytest.approx(18.0)
