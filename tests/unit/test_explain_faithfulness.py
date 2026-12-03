from __future__ import annotations

import pytest
import torch

from explain.faithfulness import expand_subgraph_scores_to_nodes

pytestmark = pytest.mark.unit


def test_expand_subgraph_scores_to_nodes():
    subgraph_scores = torch.tensor([10.0, 20.0, 30.0])
    subgraph_node_batch = torch.tensor([0, 0, 1, 1, 1, 2])
    node_scores = expand_subgraph_scores_to_nodes(subgraph_scores, subgraph_node_batch)
    assert torch.equal(node_scores, torch.tensor([10.0, 10.0, 20.0, 20.0, 20.0, 30.0]))


def test_expand_rejects_wrong_dim():
    with pytest.raises(ValueError, match="must be 1-D"):
        expand_subgraph_scores_to_nodes(torch.zeros(3, 1), torch.tensor([0, 1, 2]))


def test_expand_rejects_count_mismatch():
    with pytest.raises(ValueError):
        expand_subgraph_scores_to_nodes(torch.zeros(4), torch.tensor([0, 1, 2]))
