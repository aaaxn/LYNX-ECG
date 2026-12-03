from __future__ import annotations

import pytest
import torch
from torch_geometric.nn import GATv2Conv, GCNConv, GINConv, GINEConv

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


@pytest.mark.parametrize(
    ("encoder", "conv_type"),
    [("gine", GINEConv), ("gcn", GCNConv), ("gin", GINConv), ("gatv2", GATv2Conv)],
)
def test_subgraph_encoder_variants_share_forward_contract(encoder, conv_type):
    enc = SubgraphEncoder(
        in_channels=2,
        hidden_channels=32,
        mlp_hidden=64,
        num_layers=3,
        edge_dim=2,
        encoder=encoder,
        num_heads=4,
    )
    x, edge_index, edge_attr, batch = _two_subgraphs()

    out = enc(x, edge_index, edge_attr, batch, num_subgraphs=2)

    assert out.shape == (2, 32)
    assert len(enc.convs) == 3
    assert all(isinstance(conv, conv_type) for conv in enc.convs)
    if encoder == "gatv2":
        assert enc.convs[0].heads == 4
        assert enc.convs[0].concat is True
        assert enc.convs[0].out_channels == 8


def test_node_only_encoders_ignore_edge_attributes():
    x, edge_index, edge_attr, batch = _two_subgraphs()
    for encoder in ("gcn", "gin", "gatv2"):
        enc = SubgraphEncoder(hidden_channels=16, num_layers=1, encoder=encoder, num_heads=4)
        enc.eval()
        first = enc(x, edge_index, edge_attr, batch, num_subgraphs=2)
        second = enc(x, edge_index, edge_attr + 1000, batch, num_subgraphs=2)
        assert torch.equal(first, second)


def test_subgraph_encoder_num_subgraphs_fixes_output_rows():
    """The pool must size its output from num_subgraphs, not batch.max()+1.

    Inferring from the batch vector is a GPU sync and would silently drop
    rows for trailing subgraphs; an explicit count keeps row i aligned with
    subgraph i regardless of the batch vector's max.
    """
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


def test_gatv2_heads_must_divide_hidden_width():
    with pytest.raises(ValueError, match="must be divisible"):
        SubgraphEncoder(hidden_channels=30, encoder="gatv2", num_heads=4)
