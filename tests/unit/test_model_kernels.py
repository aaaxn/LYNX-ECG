from __future__ import annotations

import copy
import math

import numpy as np
import pytest
import torch
from torch import nn
from torch.nn import functional as F  # noqa: N812
from torch_geometric.nn import GINEConv

from lynx_ecg.data.visibility import dual_visibility_edges
from lynx_ecg.model import attention_kernels, message_kernels
from lynx_ecg.model.beat_encoder import BeatGraphEncoder

pytestmark = pytest.mark.gpu


def _beats_batch(lengths: tuple[int, ...], seed: int = 3) -> dict[str, torch.Tensor | int]:
    rng = np.random.default_rng(seed)
    xs, ts, batches, edges, attrs = [], [], [], [], []
    offset = 0
    for bi, k in enumerate(lengths):
        t_u16 = np.sort(rng.choice(240, size=k, replace=False)).astype(np.uint16)
        y_i16 = rng.integers(-600, 600, size=k, dtype=np.int16)
        t_s, y_f = t_u16.astype(np.float32) / 300.0, y_i16.astype(np.float32) / 256.0
        e_local, _ = dual_visibility_edges(t_u16, y_i16, np.array([0, k], np.int64))
        x = rng.standard_normal((k, 6)).astype(np.float32)
        x[:, 0] = y_f
        xs.append(x)
        ts.append(t_s - float(t_s[k // 2]))
        batches.append(np.full(k, bi, dtype=np.int64))
        edges.append(e_local.astype(np.int64) + offset)
        attrs.append(
            np.stack([t_s[e_local[1]] - t_s[e_local[0]], y_f[e_local[1]] - y_f[e_local[0]]], -1)
        )
        offset += k
    return {
        "x": torch.from_numpy(np.concatenate(xs)).cuda(),
        "edge_index": torch.from_numpy(np.concatenate(edges, axis=1)).long().cuda(),
        "edge_attr": torch.from_numpy(np.concatenate(attrs)).float().cuda(),
        "batch": torch.from_numpy(np.concatenate(batches)).long().cuda(),
        "num_graphs": len(lengths),
        "node_rpeak_t": torch.from_numpy(np.concatenate(ts)).float().cuda(),
    }


@pytest.mark.parametrize("hidden", [32, 128])
def test_gine_block_values_and_gradients_equal_pyg(hidden: int) -> None:
    gen = torch.Generator().manual_seed(1)
    h = torch.randn(203, hidden, generator=gen)
    edge_index = torch.randint(0, 203, (2, 900), generator=gen)
    edge_attr = torch.randn(900, 2, generator=gen)
    torch.manual_seed(0)
    mlp = nn.Sequential(nn.Linear(hidden, 2 * hidden), nn.ReLU(), nn.Linear(2 * hidden, hidden))
    conv_ref, norm_ref = GINEConv(mlp, train_eps=True, edge_dim=2), nn.LayerNorm(hidden)
    with torch.no_grad():
        conv_ref.eps.fill_(0.3)
        norm_ref.weight.uniform_(0.5, 1.5)
        norm_ref.bias.uniform_(-0.5, 0.5)
    conv_cu, norm_cu = copy.deepcopy(conv_ref).cuda(), copy.deepcopy(norm_ref).cuda()
    weights = torch.randn(203, hidden, generator=torch.Generator().manual_seed(2))

    h_ref = h.clone().requires_grad_(True)
    out_ref = norm_ref(h_ref + conv_ref(h_ref, edge_index, edge_attr=edge_attr))
    (out_ref * weights).sum().backward()

    h_cu = h.cuda().requires_grad_(True)
    graph = message_kernels.build_message_graph(edge_index.cuda(), edge_attr.cuda(), h.size(0))
    out_cu = message_kernels.gine_block(
        h_cu, graph, conv_cu.lin, conv_cu.eps, conv_cu.nn[0], conv_cu.nn[2], norm_cu, 0.0
    )
    (out_cu * weights.cuda()).sum().backward()

    torch.testing.assert_close(out_cu.cpu(), out_ref, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(h_cu.grad.cpu(), h_ref.grad, rtol=1e-3, atol=1e-5)
    for ref_m, cu_m in ((conv_ref, conv_cu), (norm_ref, norm_cu)):
        for (name, pr), pc in zip(ref_m.named_parameters(), cu_m.parameters(), strict=True):
            assert pc.grad is not None, name
            torch.testing.assert_close(pc.grad.cpu(), pr.grad, rtol=1e-3, atol=1e-5, msg=name)


@pytest.mark.parametrize("lengths", [(1, 2, 5, 16, 17, 32), (1, 3, 9, 16)])
def test_beat_encoder_kernels_match_pytorch_and_varied_sizes(
    lengths: tuple[int, ...], monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = {"gine_block": 0, "pair_bias": 0, "beat_attention": 0, "mix": 0}
    for mod, name in (
        (message_kernels, "gine_block"),
        (attention_kernels, "pair_bias"),
        (attention_kernels, "beat_attention"),
        (attention_kernels, "mix"),
    ):
        orig = getattr(mod, name)

        def wrap(*args, _orig=orig, _name=name, **kwargs):
            calls[_name] += 1
            return _orig(*args, **kwargs)

        monkeypatch.setattr(mod, name, wrap)

    torch.manual_seed(0)
    enc_k = BeatGraphEncoder(6, 128, 256, 3, 2, 4, 0.0, 0.0, 0.1, 2.0, "graph_attention").cuda()
    enc_p = copy.deepcopy(enc_k)
    enc_p.has_message_kernels = enc_p.has_attention_kernels = False

    inputs = _beats_batch(lengths)
    gen = torch.Generator("cuda").manual_seed(4)
    grad_out = (torch.randn(sum(lengths), 128, device="cuda", generator=gen) + 0.2) / sum(lengths)

    def run(enc: BeatGraphEncoder) -> tuple[torch.Tensor, torch.Tensor]:
        captured: list[torch.Tensor] = []

        def capture(_m, _i, y: torch.Tensor) -> None:
            y.retain_grad()
            captured.append(y)

        hook = enc.input_proj.register_forward_hook(capture)
        try:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out, _ = enc(**inputs)
            (out * grad_out).sum().backward()
        finally:
            hook.remove()
        assert captured[0].grad is not None
        return out.detach().float(), captured[0].grad.detach().float()

    out_k, in_grad_k = run(enc_k)
    expected_calls = {"gine_block": 3, "pair_bias": 1, "beat_attention": 3, "mix": 3}
    assert calls == expected_calls
    out_p, in_grad_p = run(enc_p)
    assert calls == expected_calls

    assert (out_k - out_p).norm() <= 0.02 * out_p.norm()
    assert (out_k - out_p).abs().max() <= 0.08
    pos = 0
    for k in lengths:
        ak, ap = in_grad_k[pos : pos + k], in_grad_p[pos : pos + k]
        assert (ak - ap).norm() <= 0.08 * ap.norm(), f"beat length {k}"
        pos += k
    for (name, pk), pp in zip(enc_k.named_parameters(), enc_p.parameters(), strict=True):
        assert pk.grad is not None and pp.grad is not None, name
        ak, ap = pk.grad.float(), pp.grad.float()
        assert (ak - ap).norm() <= 0.03 + 0.10 * ap.norm(), name


def test_kernel_dropout_mask_consistency_and_mean() -> None:
    p, bf16 = 0.5, torch.bfloat16
    mlp = nn.Sequential(nn.Linear(128, 256), nn.ReLU(), nn.Linear(256, 128)).cuda()
    conv, norm = GINEConv(mlp, train_eps=True, edge_dim=2).cuda(), nn.LayerNorm(128).cuda()
    with torch.no_grad():
        for t in (conv.nn[0].weight, conv.nn[0].bias, conv.nn[2].weight, norm.bias):
            t.zero_()
        conv.nn[2].bias.fill_(1.0)
        norm.weight.fill_(1.0)
    empty_e = torch.empty((2, 0), dtype=torch.long, device="cuda")
    graph = message_kernels.build_message_graph(empty_e, torch.empty((0, 2), device="cuda"), 1)

    def run_gine(hi: torch.Tensor, drop: float) -> torch.Tensor:
        return message_kernels.gine_block(
            hi, graph, conv.lin, conv.eps, conv.nn[0], conv.nn[2], norm, drop
        )

    h = torch.zeros((1, 128), device="cuda", requires_grad=True)
    out = run_gine(h, p)
    mask_fwd = (out[0] > 0).float() / (1.0 - p)
    ref_out = F.layer_norm(mask_fwd[None], (128,), eps=norm.eps)
    torch.testing.assert_close(out, ref_out, atol=1e-5, rtol=1e-4)
    g = torch.randn((1, 128), device="cuda", generator=torch.Generator("cuda").manual_seed(5))
    (out * g).sum().backward()
    assert h.grad is not None and conv.nn[2].bias.grad is not None
    torch.testing.assert_close(conv.nn[2].bias.grad, h.grad[0] * mask_fwd, atol=1e-5, rtol=1e-4)
    kept = torch.stack([(run_gine(h.detach(), 0.3)[0] > 0).float() for _ in range(300)]).mean()
    assert kept.item() == pytest.approx(0.7, abs=0.03)

    k = 8
    x = torch.zeros((k, 128), dtype=bf16, device="cuda")
    w_qkv, b_qkv = x.new_zeros((384, 128)), x.new_zeros(384)
    eye_k = torch.eye(k, dtype=bf16, device="cuda")
    for head in range(4):
        s = slice(head * 32, head * 32 + k)
        x[:, s], w_qkv[256 + head * 32 : 256 + head * 32 + k, s] = eye_k, eye_k
    offsets = torch.tensor([0, k], dtype=torch.long, device="cuda")
    cos, sin = torch.ones((k, 16), device="cuda"), torch.zeros((k, 16), device="cuda")
    bias = x.new_zeros((4, 1, k, k)).requires_grad_(True)
    affine = torch.zeros((4, 32), device="cuda")

    def run_attn(xi: torch.Tensor, wi: torch.Tensor, bi: torch.Tensor, drop: float) -> torch.Tensor:
        return attention_kernels.beat_attention(
            xi, wi, b_qkv, offsets, cos, sin, bi, affine, drop, 1e-5, False
        )[0]

    out_a = run_attn(x, w_qkv, bias, p)
    factor_fwd = out_a.view(k, 4, 32)[:, :, :k].permute(1, 0, 2).float() * k
    go = torch.randn_like(out_a)
    (out_a * go).sum().backward()
    dp = go.view(k, 4, 32)[:, :, :k].permute(1, 0, 2).float() * factor_fwd
    assert bias.grad is not None
    torch.testing.assert_close(
        bias.grad[:, 0].float(), (dp - dp.mean(-1, keepdim=True)) / k, atol=2e-2, rtol=2e-2
    )

    xr, wr, br = (
        torch.randn_like(x),
        torch.randn_like(w_qkv) * 0.1,
        torch.randn_like(bias) * 0.1,
    )
    with torch.no_grad():
        det = run_attn(xr, wr, br, 0.0).float()
        avg = torch.stack([run_attn(xr, wr, br, 0.3).float() for _ in range(800)]).mean(0)
    torch.testing.assert_close(avg, det, atol=4e-2, rtol=4e-2)

    z = torch.zeros((1, 128), dtype=bf16, device="cuda")
    eye = F.pad(torch.eye(128, dtype=bf16, device="cuda"), (0, 128))
    b1 = torch.ones(256, dtype=bf16, device="cuda", requires_grad=True)
    ones, zf = torch.ones(128, device="cuda"), torch.zeros(128, device="cuda")
    w0, wu = z.new_zeros((128, 128)), z.new_zeros((256, 128))
    out_m = attention_kernels.mix(
        z, z, w0, z[0], ones, zf, zf, wu, b1, eye, z[0], ones, None, None, 0.0, p, 1e-5, 0.0
    )[0]
    mask_h = (out_m[0] > 0).float() / (1.0 - p)
    gm = torch.randn((1, 128), device="cuda")
    (out_m * gm).sum().backward()
    gp = 0.5 * (1.0 + math.erf(1.0 / math.sqrt(2.0))) + math.exp(-0.5) / math.sqrt(2.0 * math.pi)
    assert b1.grad is not None
    torch.testing.assert_close(b1.grad[:128].float(), gm[0] * mask_h * gp, atol=2e-2, rtol=2e-2)
