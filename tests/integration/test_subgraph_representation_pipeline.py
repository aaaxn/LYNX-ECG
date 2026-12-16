from __future__ import annotations

import pytest
import torch

from tests.fixtures.synthetic_graph_hdf5 import build_tiny_hdf5

pytestmark = pytest.mark.integration


def _representation(adjacency: str, edge_attributes: str):
    from config.train_models import SubgraphRepresentationConfig

    return SubgraphRepresentationConfig(
        adjacency=adjacency,
        edge_attributes=edge_attributes,
    )


def _dataset(h5_path: str, adjacency: str, edge_attributes: str, *, symmetrize: bool = False):
    from training.dataset import ExamGraphDataset

    return ExamGraphDataset(
        h5_path,
        exam_indices=[0, 1, 2],
        num_leads=2,
        subgraph_representation=_representation(adjacency, edge_attributes),
        symmetrize_edges=symmetrize,
    )


def test_all_four_cells_preserve_non_edge_exam_tensors(tmp_path) -> None:
    h5_path = build_tiny_hdf5(tmp_path)
    items = {
        (adjacency, attrs): _dataset(h5_path, adjacency, attrs)[0]
        for adjacency in ("stored_visibility", "temporal_chain")
        for attrs in ("derived", "zero")
    }
    baseline = items[("stored_visibility", "derived")]

    invariant_fields = (
        "x",
        "subgraph_node_batch",
        "super_edge_index",
        "super_edge_step",
        "subgraph_lead",
        "subgraph_exam",
        "subgraph_beat",
        "y",
    )
    for item in items.values():
        for field in invariant_fields:
            assert torch.equal(getattr(item, field), getattr(baseline, field)), field
        assert item.x.size(0) == baseline.x.size(0)
        assert item.subgraph_lead.numel() == baseline.subgraph_lead.numel()

    assert torch.equal(
        items[("stored_visibility", "zero")].edge_index,
        baseline.edge_index,
    )
    assert torch.equal(
        items[("temporal_chain", "zero")].edge_index,
        items[("temporal_chain", "derived")].edge_index,
    )
    assert not torch.equal(
        items[("temporal_chain", "derived")].edge_index,
        baseline.edge_index,
    )
