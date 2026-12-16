from __future__ import annotations

import copy

import pytest
import torch

from models.subgraph_encoder import SubgraphEncoder

pytestmark = pytest.mark.gpu


def _random_beat_graphs(num_nodes: int, num_edges: int, num_subgraphs: int, seed: int):
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn(num_nodes, 2, generator=gen)
    edge_index = torch.randint(0, num_nodes, (2, num_edges), generator=gen)
    edge_index[1, : num_edges // 8] = 3
    edge_index[0, num_edges // 8 : num_edges // 4] = 5
    edge_attr = torch.randn(num_edges, 2, generator=gen)
    batch = torch.sort(torch.randint(0, num_subgraphs, (num_nodes,), generator=gen)).values
    return x, edge_index, edge_attr, batch


def _encoder(dropout: float, hidden: int = 32, num_layers: int = 3) -> SubgraphEncoder:
    torch.manual_seed(0)
    encoder = SubgraphEncoder(
        hidden_channels=hidden, mlp_hidden=2 * hidden, num_layers=num_layers, dropout=dropout
    )
    with torch.no_grad():
        for conv in encoder.convs:
            conv.eps.fill_(0.3)
        for norm in encoder.norms:
            norm.weight.uniform_(0.5, 1.5)
            norm.bias.uniform_(-0.5, 0.5)
    return encoder


@pytest.mark.parametrize("hidden", [32, 128])
def test_values_and_gradients_equal_the_pyg_modules(hidden: int) -> None:
    x, edge_index, edge_attr, batch = _random_beat_graphs(203, 900, 17, seed=1)
    reference = _encoder(dropout=0.3, hidden=hidden).eval()
    fused = copy.deepcopy(reference).cuda()
    weights = torch.randn(17, hidden, generator=torch.Generator().manual_seed(2))

    x_ref = x.clone().requires_grad_(True)
    out_ref = reference(x_ref, edge_index, edge_attr, batch, num_subgraphs=17)
    (out_ref * weights).sum().backward()

    x_cuda = x.cuda().requires_grad_(True)
    out = fused(x_cuda, edge_index.cuda(), edge_attr.cuda(), batch.cuda(), num_subgraphs=17)
    (out * weights.cuda()).sum().backward()

    torch.testing.assert_close(out.cpu(), out_ref, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(x_cuda.grad.cpu(), x_ref.grad, rtol=1e-3, atol=1e-5)
    for (name, p_ref), p in zip(reference.named_parameters(), fused.parameters(), strict=True):
        assert p.grad is not None, name
        torch.testing.assert_close(p.grad.cpu(), p_ref.grad, rtol=1e-3, atol=1e-5, msg=name)


def test_autocast_pools_beats_over_256_nodes_in_float32() -> None:
    sizes = (600, 300, 40)
    gen = torch.Generator().manual_seed(4)
    batch = torch.cat([torch.full((size,), i) for i, size in enumerate(sizes)])
    first = [0, sizes[0], sizes[0] + sizes[1]]
    src, dst = [], []
    for start, size in zip(first, sizes, strict=True):
        nodes = torch.arange(start, start + size)
        src += [start + torch.randint(0, size, (24 * size,), generator=gen), nodes]
        dst += [nodes.repeat_interleave(24), torch.full((size,), start)]
    edge_index = torch.stack([torch.cat(src), torch.cat(dst)]).cuda()
    x = torch.randn(len(batch), 2, generator=gen).cuda()
    edge_attr = torch.randn(edge_index.shape[1], 2, generator=gen).cuda()
    encoder = _encoder(dropout=0.0, hidden=128).cuda().eval()
    batch = batch.cuda()

    with torch.no_grad():
        exact = encoder(x, edge_index, edge_attr, batch, num_subgraphs=3)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            nodes = encoder.node_embeddings(x, edge_index, edge_attr)
            out = encoder(x, edge_index, edge_attr, batch, num_subgraphs=3)

    error = (out.float() - exact).norm(dim=1) / exact.norm(dim=1)
    # Measured 0.0042 to 0.0045 for every beat size over ten graphs, about the bfloat16 unit
    # roundoff 2**-8 that the stored tensors and weights carry; a bfloat16 pool gave 0.009,
    # 0.24 and 0.51 for 40, 300 and 600 nodes.
    assert (error < 2**-7).all(), error
    assert nodes.dtype == out.dtype == torch.float32


def test_dropout_uses_one_mask_for_values_and_gradients() -> None:
    x, edge_index, edge_attr, batch = (t.cuda() for t in _random_beat_graphs(203, 900, 17, seed=3))
    encoder = _encoder(dropout=0.5).cuda().train()
    weights = torch.randn(17, 32, device="cuda")
    direction = torch.randn_like(x)

    def loss(at: torch.Tensor) -> torch.Tensor:
        torch.manual_seed(7)
        return (encoder(at, edge_index, edge_attr, batch, num_subgraphs=17) * weights).sum()

    x0 = x.clone().requires_grad_(True)
    (grad,) = torch.autograd.grad(loss(x0), x0)
    step = 1e-3
    numeric = (loss(x + step * direction) - loss(x - step * direction)) / (2 * step)
    torch.testing.assert_close((grad * direction).sum(), numeric, rtol=2e-2, atol=1e-3)

    torch.manual_seed(8)
    other_mask = encoder(x, edge_index, edge_attr, batch, num_subgraphs=17)
    assert not torch.equal(other_mask, encoder(x, edge_index, edge_attr, batch, num_subgraphs=17))
