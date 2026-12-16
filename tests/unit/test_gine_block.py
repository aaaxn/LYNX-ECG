from __future__ import annotations

import copy

import pytest
import torch
import torch.nn as nn
from torch_geometric.nn import GINEConv

pytestmark = pytest.mark.gpu


def _random_graph(num_nodes: int, num_edges: int, hidden: int, seed: int):
    gen = torch.Generator().manual_seed(seed)
    h = torch.randn(num_nodes, hidden, generator=gen)
    edge_index = torch.randint(0, num_nodes, (2, num_edges), generator=gen)
    edge_attr = torch.randn(num_edges, 2, generator=gen)
    return h, edge_index, edge_attr


def _block(hidden: int):
    torch.manual_seed(0)
    mlp = nn.Sequential(nn.Linear(hidden, 2 * hidden), nn.ReLU(), nn.Linear(2 * hidden, hidden))
    conv = GINEConv(mlp, train_eps=True, edge_dim=2)
    norm = nn.LayerNorm(hidden)
    with torch.no_grad():
        conv.eps.fill_(0.3)
        norm.weight.uniform_(0.5, 1.5)
        norm.bias.uniform_(-0.5, 0.5)
    return conv, norm


@pytest.mark.parametrize("hidden", [32, 128])
def test_gine_block_values_and_gradients_equal_pyg(hidden: int) -> None:
    from models import gine_block

    h, edge_index, edge_attr = _random_graph(203, 900, hidden, seed=1)
    conv_ref, norm_ref = _block(hidden)
    conv_cu, norm_cu = copy.deepcopy(conv_ref).cuda(), copy.deepcopy(norm_ref).cuda()
    weights = torch.randn(203, hidden, generator=torch.Generator().manual_seed(2))

    h_ref = h.clone().requires_grad_(True)
    out_ref = norm_ref(h_ref + conv_ref(h_ref, edge_index, edge_attr=edge_attr))
    (out_ref * weights).sum().backward()

    h_cu = h.cuda().requires_grad_(True)
    graph = gine_block.build_message_graph(edge_index.cuda(), edge_attr.cuda(), h.size(0))
    out_cu = gine_block.gine_block(
        h_cu, graph, conv_cu.lin, conv_cu.eps, conv_cu.nn[0], conv_cu.nn[2], norm_cu, 0.0
    )
    (out_cu * weights.cuda()).sum().backward()

    torch.testing.assert_close(out_cu.cpu(), out_ref, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(h_cu.grad.cpu(), h_ref.grad, rtol=1e-3, atol=1e-5)
    for (name, p_ref), p_cu in zip(conv_ref.named_parameters(), conv_cu.parameters(), strict=True):
        assert p_cu.grad is not None, name
        torch.testing.assert_close(p_cu.grad.cpu(), p_ref.grad, rtol=1e-3, atol=1e-5, msg=name)
