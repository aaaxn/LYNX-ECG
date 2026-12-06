from __future__ import annotations

import copy
import os
import subprocess
import sys

import pytest
import torch
from torch_geometric.nn import global_mean_pool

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


def test_autocast_error_against_float64_is_near_the_error_of_the_pyg_modules() -> None:
    x, edge_index, edge_attr, batch = _random_beat_graphs(2000, 6000, 60, seed=5)
    encoder = _encoder(dropout=0.0, hidden=128).train()
    weights = torch.randn(60, 128, generator=torch.Generator().manual_seed(2))

    exact = copy.deepcopy(encoder).double()
    out_exact = exact(x.double(), edge_index, edge_attr.double(), batch, num_subgraphs=60)
    grads_exact = torch.autograd.grad((out_exact * weights).sum(), list(exact.parameters()))

    encoder.cuda()
    x, edge_index, edge_attr, batch = x.cuda(), edge_index.cuda(), edge_attr.cuda(), batch.cuda()

    def pyg_forward() -> torch.Tensor:
        h = encoder.input_proj(x)
        for conv, norm in zip(encoder.convs, encoder.norms, strict=True):
            h = norm(h + conv(h, edge_index, edge_attr=edge_attr))
        return global_mean_pool(h, batch, size=60)

    def kernel_forward() -> torch.Tensor:
        return encoder(x, edge_index, edge_attr, batch, num_subgraphs=60)

    def errors(forward) -> dict[str, float]:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = forward().float()
        grads = torch.autograd.grad((out * weights.cuda()).sum(), list(encoder.parameters()))
        names = ["output", *(name for name, _ in encoder.named_parameters())]
        pairs = zip([out, *grads], [out_exact.detach(), *grads_exact], strict=True)
        return {
            name: float((got.double().cpu() - want).norm() / want.norm())
            for name, (got, want) in zip(names, pairs, strict=True)
        }

    pyg_errors, kernel_errors = errors(pyg_forward), errors(kernel_forward)
    for name, error in kernel_errors.items():
        # The gradient of eps is one number, a sum with cancellation: bfloat16 rounding
        # moves it by several percent on both paths.
        limit = 0.25 if name.endswith(".eps") else 2 * pyg_errors[name] + 0.005
        assert error < limit, (name, error, pyg_errors[name])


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
            out = encoder(x, edge_index, edge_attr, batch, num_subgraphs=3)

    error = (out.float() - exact).norm(dim=1) / exact.norm(dim=1)
    # Measured 0.0042 to 0.0045 for every beat size over ten graphs, about the bfloat16 unit
    # roundoff 2**-8 that the stored tensors and weights carry; a bfloat16 pool gave 0.009,
    # 0.24 and 0.51 for 40, 300 and 600 nodes.
    assert (error < 2**-7).all(), error
    assert out.dtype == torch.float32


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


def test_dropout_zeroes_the_expected_share_and_rescales_the_rest() -> None:
    from models.gine_block import _residual_norm_kernel

    nodes, channels, drop_p = 4096, 32, 0.25
    ones, zeros = torch.ones(channels, device="cuda"), torch.zeros(channels, device="cuda")

    def residual_norm(h: torch.Tensor, y: torch.Tensor, norm_eps: float) -> torch.Tensor:
        out = torch.empty_like(h)
        _residual_norm_kernel[(nodes // 16,)](
            h, y, out, ones, zeros, nodes, 123, drop_p, norm_eps,
            channels=channels, rows=16, dropout=True,
        )  # fmt: skip
        return out

    centered = residual_norm(
        torch.zeros(nodes, channels, device="cuda"), ones.repeat(nodes, 1), 1e12
    )
    kept = centered > centered.mean(dim=1, keepdim=True)
    assert abs(kept.float().mean().item() - (1 - drop_p)) < 0.01

    h = torch.linspace(-1, 1, channels, device="cuda").repeat(nodes, 1)
    y = torch.rand(nodes, channels, device="cuda") + 0.5
    expected = torch.nn.functional.layer_norm(h + kept * y / (1 - drop_p), (channels,), eps=1e-5)
    readable = kept.any(dim=1)
    torch.testing.assert_close(
        residual_norm(h, y, 1e-5)[readable], expected[readable], rtol=1e-4, atol=1e-5
    )


@pytest.mark.parametrize("tensor", ["x", "edge_attr"])
def test_nan_input_gives_nan_where_the_pyg_modules_give_nan(tensor: str) -> None:
    x, edge_index, edge_attr, batch = _random_beat_graphs(203, 900, 17, seed=1)
    if tensor == "x":
        x[150, 1] = float("nan")
    else:
        edge_attr[600, 1] = float("nan")
    reference = _encoder(dropout=0.0, num_layers=1).eval()
    fused = copy.deepcopy(reference).cuda()

    x_ref = x.clone().requires_grad_(True)
    out_ref = reference(x_ref, edge_index, edge_attr, batch, num_subgraphs=17)
    out_ref.sum().backward()

    x_cuda = x.cuda().requires_grad_(True)
    out = fused(x_cuda, edge_index.cuda(), edge_attr.cuda(), batch.cuda(), num_subgraphs=17)
    out.sum().backward()

    is_nan = out_ref.isnan()
    assert is_nan.any()
    assert not is_nan.all()
    assert torch.equal(out.isnan().cpu(), is_nan)
    torch.testing.assert_close(out.cpu()[~is_nan], out_ref[~is_nan], rtol=1e-4, atol=1e-5)
    assert torch.equal(x_cuda.grad.isnan().cpu(), x_ref.grad.isnan())


@pytest.mark.parametrize(("row", "node"), [(0, 3), (0, -1), (1, 3), (1, -1)])
def test_node_index_out_of_range_stops_the_process(row: int, node: int) -> None:
    # A device-side assertion ends the CUDA context of its process, so a child process runs it.
    script = """
import sys
import torch
from models.gine_block import build_message_graph

edge_index = torch.tensor([[0, 1, 2], [1, 2, 0]], device="cuda")
edge_index[int(sys.argv[1]), 1] = int(sys.argv[2])
build_message_graph(edge_index, torch.zeros(3, 2, device="cuda"), num_nodes=3)
torch.cuda.synchronize()
"""
    result = subprocess.run(
        [sys.executable, "-c", script, str(row), str(node)],
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    assert "edge_index has a node index outside" in result.stderr


def test_edge_attr_that_requires_grad_is_an_error() -> None:
    x, edge_index, edge_attr, batch = (t.cuda() for t in _random_beat_graphs(203, 900, 17, seed=1))
    encoder = _encoder(dropout=0.0).cuda()
    with pytest.raises(NotImplementedError, match="edge_attr"):
        encoder(x, edge_index, edge_attr.requires_grad_(True), batch, num_subgraphs=17)
