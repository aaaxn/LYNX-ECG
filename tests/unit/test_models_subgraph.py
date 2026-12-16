from __future__ import annotations

import pytest
import torch
from torch_geometric.nn import GINEConv

from models.subgraph_encoder import SubgraphEncoder

pytestmark = pytest.mark.unit


def _two_subgraphs():
    n = 5
    x = torch.randn(2 * n, 2)
    e0 = torch.tensor([[i, (i + 1) % n] for i in range(n)] + [[(i + 1) % n, i] for i in range(n)]).T
    e1 = e0 + n
    edge_index = torch.cat([e0, e1], dim=1).long()
    edge_attr = torch.randn(edge_index.size(1), 2)
    batch = torch.cat([torch.zeros(n, dtype=torch.long), torch.ones(n, dtype=torch.long)])
    return x, edge_index, edge_attr, batch


def test_subgraph_encoder_gine_forward_contract():
    enc = SubgraphEncoder(
        in_channels=2,
        hidden_channels=32,
        mlp_hidden=64,
        num_layers=3,
        edge_dim=2,
        encoder="gine",
    )
    x, edge_index, edge_attr, batch = _two_subgraphs()

    out = enc(x, edge_index, edge_attr, batch, num_subgraphs=2)

    assert out.shape == (2, 32)
    assert len(enc.convs) == 3
    assert all(isinstance(conv, GINEConv) for conv in enc.convs)


def test_subgraph_encoder_num_subgraphs_fixes_output_rows():
    enc = SubgraphEncoder(
        in_channels=2, hidden_channels=32, mlp_hidden=64, num_layers=2, edge_dim=2
    )
    x, edge_index, edge_attr, batch = _two_subgraphs()
    out = enc(x, edge_index, edge_attr, batch, num_subgraphs=3)
    assert out.shape == (3, 32)
    assert torch.all(out[2] == 0)


def test_subgraph_encoder_invalid_layers():
    with pytest.raises(ValueError, match="num_layers"):
        SubgraphEncoder(num_layers=0)
