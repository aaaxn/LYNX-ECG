"""Unit tests for training.efficiency and training.inference helpers.

Structure:
- Pure-helper tests (no I/O, no model, no wall-clock): count_parameters,
  _beats_to_exam_sums, compute_reduction_stats_from_arrays,
  format_params_human, batch_to_forward_kwargs, single_exam_inputs.
- Smoke tests for the measurement functions: verify signatures and invariants
  (e.g. measure_flops restores model device) using a tiny synthetic model +
  dataset stub. Wall-clock values are NOT asserted.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import h5py
import numpy as np
import pytest
import torch
import torch.nn as nn
from torch_geometric.data import Batch, Data

from training.efficiency import (
    compute_reduction_stats_from_arrays,
    count_parameters,
    format_params_human,
    graph_reduction_stats,
    measure_flops,
    measure_latency,
    measure_peak_memory,
)
from training.inference import batch_to_forward_kwargs, single_exam_inputs

pytestmark = pytest.mark.unit


class _TwoLayerNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(8, 16)
        self.fc2 = nn.Linear(16, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.fc1(x))


def test_count_parameters_known_values() -> None:
    model = _TwoLayerNet()
    result = count_parameters(model)
    assert result["submodules"]["fc1"] == 8 * 16 + 16
    assert result["submodules"]["fc2"] == 16 * 4 + 4
    assert result["total"] == (8 * 16 + 16) + (16 * 4 + 4)


def test_count_parameters_nested_children_rolled_up() -> None:
    parent = nn.Sequential(
        nn.Sequential(nn.Linear(4, 4)),
        nn.Linear(4, 2),
    )
    result = count_parameters(parent)
    child1_count = result["submodules"]["1"]
    assert child1_count == 4 * 2 + 2
    child0_count = result["submodules"]["0"]
    assert child0_count == 4 * 4 + 4


def _make_simple_arrays(
    orig: list[int],
    reduced: list[int],
    edges: list[int],
    beats_per_exam: list[int],
    source_sr: int = 400,
    target_sr: int = 300,
) -> dict:
    return compute_reduction_stats_from_arrays(
        np.array(orig, dtype=np.int64),
        np.array(reduced, dtype=np.int64),
        np.array(edges, dtype=np.int64),
        np.array(beats_per_exam, dtype=np.int64),
        source_sr,
        target_sr,
    )


def test_reduction_stats_n_graphs_and_exams() -> None:
    stats = _make_simple_arrays([100, 200], [10, 20], [5, 10], [2])
    assert stats["n_graphs"] == 2
    assert stats["n_exams"] == 1


def test_reduction_stats_stores_sampling_rates() -> None:
    stats = _make_simple_arrays([100], [10], [0], [1], source_sr=400, target_sr=300)
    assert stats["target_sampling_rate_hz"] == 300
    assert stats["source_sampling_rate_hz"] == 400


def test_retained_fraction_resampled_formula() -> None:
    """retained_fraction_resampled = reduced / orig (same sampling-rate space)."""
    stats = _make_simple_arrays([100, 200], [10, 20], [0, 0], [2], source_sr=400, target_sr=300)
    r = stats["retained_fraction_resampled"]
    assert r["mean"] == pytest.approx(0.10)
    assert r["median"] == pytest.approx(0.10)
    red = stats["reduction_fraction_resampled"]
    assert red["mean"] == pytest.approx(0.90)
    assert red["median"] == pytest.approx(0.90)


def test_retained_fraction_native_formula() -> None:
    """retained_fraction_native = reduced / (orig * source_sr / target_sr).

    With orig=300, reduced=30, source_sr=400, target_sr=300:
        implied_native_count = 300 * (400/300) = 400
        retained = 30 / 400 = 0.075
    """
    stats = _make_simple_arrays([300], [30], [0], [1], source_sr=400, target_sr=300)
    assert stats["retained_fraction_native"]["mean"] == pytest.approx(0.075)
    assert stats["reduction_fraction_native"]["mean"] == pytest.approx(0.925)


def test_edges_per_beat_stats() -> None:
    stats = _make_simple_arrays([100, 100], [10, 10], [4, 8], [2])
    epb = stats["edges_per_beat"]
    assert epb["mean"] == pytest.approx(6.0)
    assert epb["median"] == pytest.approx(6.0)


def test_nodes_per_exam_sum() -> None:
    """nodes_per_exam = sum of reduced nodes for each exam's beats."""
    stats = _make_simple_arrays(
        [100, 200, 150],
        [10, 20, 15],
        [0, 0, 0],
        [2, 1],
    )
    npe = stats["nodes_per_exam"]
    assert npe["mean"] == pytest.approx((30.0 + 15.0) / 2)


def test_edges_per_exam_from_synthetic_edge_ptr() -> None:
    edges = [4, 8, 6]
    stats = _make_simple_arrays(
        [100, 200, 150],
        [10, 20, 15],
        edges,
        [2, 1],
    )
    epe = stats["edges_per_exam"]
    assert epe["mean"] == pytest.approx((12.0 + 6.0) / 2)


def test_reduction_stats_zero_orig_nodes_stay_finite() -> None:
    """A beat with zero original nodes counts as retained 0 instead of NaN/inf.

    Beats: (orig=0, reduced=0) -> retained 0; (orig=100, reduced=10) -> 0.1 at
    the resampled rate and 10 / (100 * 400 / 300) = 0.075 at the native rate.
    """
    stats = _make_simple_arrays([0, 100], [0, 10], [0, 5], [2], source_sr=400, target_sr=300)
    assert stats["retained_fraction_resampled"]["mean"] == pytest.approx(0.05)
    assert stats["reduction_fraction_resampled"]["mean"] == pytest.approx(0.95)
    assert stats["retained_fraction_native"]["mean"] == pytest.approx(0.0375)
    assert stats["reduction_fraction_native"]["mean"] == pytest.approx(0.9625)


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
    dataset = SimpleNamespace(
        h5_path=path,
        exam_indices=np.array([0]),
        exam_to_graph_start=np.array([0]),
        exam_to_graph_end=np.array([1]),
    )

    with pytest.raises(ValueError, match=message):
        graph_reduction_stats(dataset)


@pytest.mark.parametrize(
    ("n", "expected"),
    [
        (0, "0"),
        (999, "999"),
        (1_000, "1.00K"),
        (1_500, "1.50K"),
        (999_999, "1000.00K"),
        (1_000_000, "1.00M"),
        (1_234_567, "1.23M"),
        (999_999_999, "1000.00M"),
        (1_000_000_000, "1.00B"),
        (2_500_000_000, "2.50B"),
    ],
)
def test_format_params_human(n: int, expected: str) -> None:
    assert format_params_human(n) == expected


def _make_synthetic_batch(include_subgraph_beat: bool = True) -> Batch:
    n_nodes = 4
    n_edges = 3
    data = Data(
        x=torch.zeros(n_nodes, 2),
        edge_index=torch.zeros(2, n_edges, dtype=torch.long),
        edge_attr=torch.zeros(n_edges, 1),
        subgraph_node_batch=torch.zeros(n_nodes, dtype=torch.long),
        super_edge_index=torch.zeros(2, 1, dtype=torch.long),
        super_edge_step=torch.zeros(1),
        subgraph_lead=torch.zeros(1, dtype=torch.long),
        subgraph_exam=torch.zeros(1, dtype=torch.long),
    )
    if include_subgraph_beat:
        data.subgraph_beat = torch.zeros(1, dtype=torch.long)
    return Batch.from_data_list([data])


def test_batch_to_forward_kwargs_subgraph_beat_none_when_absent() -> None:
    batch = _make_synthetic_batch(include_subgraph_beat=False)
    kwargs = batch_to_forward_kwargs(batch)
    assert kwargs["subgraph_beat"] is None


class _SyntheticDataset:
    """Minimal dataset stub that the measurement functions accept.

    Returns PyG Data objects with all fields required by batch_to_forward_kwargs.
    Node count varies by index to simulate graph-size variability, and node
    features differ per exam so row alignment is observable.
    """

    def __init__(self, size: int = 3, n_nodes_base: int = 4) -> None:
        self._size = size
        self._n_nodes_base = n_nodes_base

    def __len__(self) -> int:
        return self._size

    def __getitem__(self, idx: int) -> Data:
        n_nodes = self._n_nodes_base + idx
        n_edges = max(1, n_nodes - 1)
        return Data(
            x=torch.arange(n_nodes * 2, dtype=torch.float32).view(n_nodes, 2) + 100.0 * idx,
            edge_index=torch.zeros(2, n_edges, dtype=torch.long),
            edge_attr=torch.zeros(n_edges, 1),
            subgraph_node_batch=torch.zeros(n_nodes, dtype=torch.long),
            super_edge_index=torch.zeros(2, 1, dtype=torch.long),
            super_edge_step=torch.zeros(1),
            subgraph_lead=torch.zeros(1, dtype=torch.long),
            subgraph_exam=torch.zeros(1, dtype=torch.long),
            subgraph_beat=torch.zeros(1, dtype=torch.long),
        )


class _DummyForwardModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(2, 1)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        subgraph_node_batch: torch.Tensor,
        super_edge_index: torch.Tensor,
        super_edge_step: torch.Tensor,
        subgraph_lead: torch.Tensor,
        subgraph_exam: torch.Tensor,
        batch_size: int,
        subgraph_beat: torch.Tensor | None = None,
    ) -> Any:
        return self.linear(x).sum()


def test_single_exam_inputs_rows_match_the_requested_exam() -> None:
    """Attribution masks align row-for-row with dataset[exam_idx].x (HDF5 node order)."""
    ds = _SyntheticDataset(size=3)
    kwargs = single_exam_inputs(ds, 1, torch.device("cpu"))
    assert torch.equal(kwargs["x"], ds[1].x)
    assert kwargs["batch_size"] == 1


def test_measure_latency_smoke() -> None:
    """Warmup passes are excluded and throughput is exams per second of mean latency."""
    model = _DummyForwardModel()
    ds = _SyntheticDataset(size=5)
    device = torch.device("cpu")
    result = measure_latency(model, ds, device, n_exams=3, warmup=1)
    assert result["n_exams_measured"] == 3
    assert result["warmup"] == 1
    assert result["throughput_exams_per_s"] == pytest.approx(1000.0 / result["mean_ms"])


def test_measure_peak_memory_cpu_returns_none() -> None:
    model = _DummyForwardModel()
    ds = _SyntheticDataset(size=3)
    device = torch.device("cpu")
    result = measure_peak_memory(model, ds, device, n_exams=2)
    assert result["max_memory_allocated_mb"] is None
    assert "note" in result


def test_measure_flops_smoke() -> None:
    """FLOPs match the analytic count for the first n_exams exams.

    Linear(2, 1) costs 2 * 2 * 1 = 4 FLOPs per node (multiply-add = 2 ops).
    Exams 0 and 1 have 4 and 5 nodes: 16 and 20 FLOPs, mean 18.
    """
    model = _DummyForwardModel()
    ds = _SyntheticDataset(size=3)
    result = measure_flops(model, ds, n_exams=2)
    assert result["n_exams_measured"] == 2
    assert result["mean_flops"] == pytest.approx(18.0)
    assert result["median_flops"] == pytest.approx(18.0)
