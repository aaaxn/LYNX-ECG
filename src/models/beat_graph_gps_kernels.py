"""CUDA bf16 path for three layers with four 32-channel heads."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor
from triton.language.extra.cuda import libdevice


@triton.jit
def _cdf(x):
    return 0.5 * (1.0 + tl.math.erf(x * 0.7071067811865476))


@triton.jit
def _gelu_grad(x, cdf):
    return cdf + 0.3989422804014327 * x * tl.exp(-0.5 * x * x)


@triton.jit
def _pairs(
    t,
    y,
    offsets,
    code,
    w1,
    b1,
    w2,
    b2,
    layer0,
    layer1,
    layer2,
    sums,
    count,
    width: tl.constexpr,
    rows: tl.constexpr,
    backward: tl.constexpr,
):
    pid = tl.program_id(0)
    p = pid * rows + tl.arange(0, rows)
    live = p < count
    beat = p // (width * width)
    i = p // width % width
    j = p % width
    start = tl.load(offsets + beat, live, 0)
    end = tl.load(offsets + beat + 1, live, 0)
    valid = (start + i < end) & (start + j < end)
    dt = tl.load(t + start + j, valid, 0.0) - tl.load(t + start + i, valid, 0.0)
    dy = tl.load(y + start + j, valid, 0.0) - tl.load(y + start + i, valid, 0.0)
    rise = libdevice.asinh(0.04 * dy / (tl.abs(dt) + 0.01))
    edge = tl.load(code + p, live, 0)
    d = tl.arange(0, 16)
    f = d[None, :]
    x = tl.where(f == 0, dt[:, None], tl.where(f == 1, dy[:, None], rise[:, None]))
    x = tl.where(f < 3, x, ((edge[:, None] != 0) & (edge[:, None] + 2 == f)).to(tl.float32))
    x = x.to(tl.bfloat16)
    a = tl.load(w1 + d[:, None] * 6 + f, f < 6, 0.0).to(tl.bfloat16)
    b = tl.load(w2 + d[:, None] * 16 + f, d[:, None] < 12, 0.0).to(tl.bfloat16)
    z = tl.dot(x, tl.trans(a)) + tl.load(b1 + d).to(tl.bfloat16)[None, :]
    z = z.to(tl.bfloat16).to(tl.float32)
    cdf = _cdf(z)
    h = (z * cdf).to(tl.bfloat16)
    layer = tl.where(d < 4, layer0, tl.where(d < 8, layer1, layer2))
    ptr = layer[None, :] + (d[None, :] % 4) * count + p[:, None]
    mask = live[:, None] & (f < 12)
    if not backward:
        out = tl.dot(h, tl.trans(b)) + tl.load(b2 + d, d < 12, 0.0).to(tl.bfloat16)[None, :]
        tl.store(ptr, out, mask)
    else:
        g = tl.load(ptr, mask, 0.0)
        dh = tl.dot(g, b).to(tl.bfloat16).to(tl.float32)
        dz = (dh * _gelu_grad(z, cdf)).to(tl.bfloat16)
        base = sums + (pid % 1024) * 316
        tl.atomic_add(base + d[:, None] * 6 + f, tl.dot(tl.trans(dz), x), f < 6, sem="relaxed")
        tl.atomic_add(base + 96 + d, tl.sum(dz.to(tl.float32), 0), sem="relaxed")
        tl.atomic_add(
            base + 112 + d[:, None] * 16 + f, tl.dot(tl.trans(g), h), d[:, None] < 12, sem="relaxed"
        )
        tl.atomic_add(base + 304 + d, tl.sum(g.to(tl.float32), 0), d < 12, sem="relaxed")


@torch.library.custom_op("lynx_ecg::pair_bias", mutates_args=())
def pair_bias(
    t: Tensor,
    y: Tensor,
    offsets: Tensor,
    code: Tensor,
    w1: Tensor,
    b1: Tensor,
    w2: Tensor,
    b2: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    out = _pair_fake(t, y, offsets, code, w1, b1, w2, b2)
    with torch.cuda.device(t.device):
        _pairs[(triton.cdiv(code.numel(), 64),)](
            t, y, offsets, code, w1, b1, w2, b2, *out, None, code.numel(), code.size(1), 64,
            False, num_warps=2,
        )  # fmt: skip
    return out


@pair_bias.register_fake
def _pair_fake(t, y, offsets, code, w1, b1, w2, b2):
    first = t.new_empty((4, *code.shape), dtype=torch.bfloat16)
    return first, torch.empty_like(first), torch.empty_like(first)


@torch.library.custom_op("lynx_ecg::pair_grad", mutates_args=())
def _pair_grad(
    g0: Tensor,
    g1: Tensor,
    g2: Tensor,
    t: Tensor,
    y: Tensor,
    offsets: Tensor,
    code: Tensor,
    w1: Tensor,
    b1: Tensor,
    w2: Tensor,
    b2: Tensor,
) -> Tensor:
    blocks = triton.cdiv(code.numel(), 64)
    sums = t.new_zeros((1024, 316))
    with torch.cuda.device(t.device):
        _pairs[(blocks,)](
            t, y, offsets, code, w1, b1, w2, b2, g0, g1, g2, sums, code.numel(), code.size(1), 64,
            True, num_warps=2,
        )  # fmt: skip
    return sums.sum(0)


@_pair_grad.register_fake
def _(g0, g1, g2, t, y, offsets, code, w1, b1, w2, b2):
    return t.new_empty(316)


def _pair_save(ctx, inputs, output):
    ctx.save_for_backward(*inputs)


def _pair_backward(ctx, g0, g1, g2):
    g = _pair_grad(g0.contiguous(), g1.contiguous(), g2.contiguous(), *ctx.saved_tensors)
    return None, None, None, None, g[:96].view(16, 6), g[96:112], g[112:304].view(12, 16), g[304:]


pair_bias.register_autograd(_pair_backward, setup_context=_pair_save)


def _seed(drop):
    return (
        torch.randint(0, 2**31 - 1, (1,), device="cpu")
        if drop
        else torch.zeros(1, dtype=torch.long, device="cpu")
    )


@triton.jit
def _keep(seed, row, col, width: tl.constexpr, cols: tl.constexpr, drop):
    offsets = row[:, None] * (width // 4) + col * (cols // 4) + tl.arange(0, cols // 4)[None, :]
    a, b, c, d = tl.rand4x(seed, offsets)
    values = tl.join(tl.join(a, c), tl.join(b, d))
    return tl.reshape(values, (row.shape[0], cols)) >= drop


@triton.jit
def _rotate(x, c, s, rows: tl.constexpr):
    a, b = tl.split(tl.reshape(x, (rows, 16, 2)))
    return tl.reshape(tl.join(a * c - b * s, a * s + b * c), (rows, 32))


@triton.jit
def _prepare(x, w, b, c, s, eps, rows: tl.constexpr):
    z = x.to(tl.float32)
    z = z - tl.sum(z, 1)[:, None] / 32
    inv = tl.rsqrt(tl.sum(z * z, 1) / 32 + eps)
    z = z * inv[:, None]
    r = _rotate(z * w[None, :] + b[None, :], c, s, rows)
    return r.to(tl.bfloat16), z, inv


@triton.jit
def _pullback(g, w, z, inv, c, s, sums, rows: tl.constexpr):
    dy = _rotate(g.to(tl.bfloat16).to(tl.float32), c, -s, rows)
    d = tl.arange(0, 32)
    tl.atomic_add(sums + d, tl.sum(dy * z, 0), sem="relaxed")
    tl.atomic_add(sums + 32 + d, tl.sum(dy, 0), sem="relaxed")
    dz = dy * w[None, :]
    return (dz - tl.sum(dz, 1)[:, None] / 32 - z * (tl.sum(dz * z, 1)[:, None] / 32)) * inv[:, None]


@triton.jit
def _attention(
    qkv,
    offsets,
    cos,
    sin,
    bias,
    affine,
    out,
    grad,
    dqkv,
    dbias,
    sums,
    seed,
    drop,
    eps,
    maps,
    dmaps,
    beats,
    heads: tl.constexpr,
    width: tl.constexpr,
    rows: tl.constexpr,
    dropout: tl.constexpr,
    backward: tl.constexpr,
):
    pid = tl.program_id(0)
    beat = pid // heads
    head = pid % heads
    start = tl.load(offsets + beat)
    length = tl.load(offsets + beat + 1) - start
    r = tl.arange(0, rows)
    d = tl.arange(0, 32)
    live = r < length
    node = start + r
    col = head * 32 + d
    ix = node[:, None] * (3 * heads * 32) + col[None, :]
    phase = node[:, None] * 16 + tl.arange(0, 16)[None, :]
    c = tl.load(cos + phase, live[:, None], 0.0)
    s = tl.load(sin + phase, live[:, None], 0.0)
    qw = tl.load(affine + d)
    kw = tl.load(affine + 64 + d)
    q, qz, qi = _prepare(
        tl.load(qkv + ix, live[:, None], 0.0), qw, tl.load(affine + 32 + d), c, s, eps, rows
    )
    k, kz, ki = _prepare(
        tl.load(qkv + ix + heads * 32, live[:, None], 0.0),
        kw,
        tl.load(affine + 96 + d),
        c,
        s,
        eps,
        rows,
    )
    v = tl.load(qkv + ix + heads * 64, live[:, None], 0.0)
    pair = ((head * beats + beat) * width + r[:, None]) * width + r[None, :]
    square = (r[:, None] < width) & (r[None, :] < width)
    entry = (pid * width + r[:, None]) * width + r[None, :]
    valid = live[:, None] & live[None, :]
    b = tl.load(bias + pair, valid, 0.0).to(tl.float32)
    scale = 0.1767766952966369
    scores = tl.dot(q, tl.trans(k)) * scale + b
    scores = tl.where(live[:, None] & ~live[None, :], -float("inf"), scores)
    ex = tl.exp(scores - tl.max(scores, 1)[:, None])
    denom = tl.sum(ex, 1)
    ex = tl.where(valid, ex, 0.0)
    if dropout:
        keep = _keep(seed, pid * rows + r, 0, rows, rows, drop)
        factor = tl.where(keep, 1.0 / (1.0 - drop), 0.0)
    else:
        factor = 1.0
    dest = node[:, None] * (heads * 32) + col[None, :]
    if not backward:
        if maps is not None:
            tl.store(maps + entry, ex / denom[:, None], square)
        result = tl.dot((ex * factor).to(tl.bfloat16), v) / denom[:, None]
        tl.store(out + dest, result, live[:, None])
    else:
        go = tl.load(grad + dest, live[:, None], 0.0)
        p = ex / denom[:, None]
        dv = tl.dot(tl.trans((p * factor).to(tl.bfloat16)), go)
        proj = sums + (beat % 256) * 512 + 128 + col
        tl.atomic_add(proj + 256, tl.sum(dv.to(tl.bfloat16).to(tl.float32), 0), sem="relaxed")
        tl.store(dqkv + ix + heads * 64, dv, live[:, None])
        dp = tl.dot(go, tl.trans(v)) * factor
        if dmaps is not None:
            dp += tl.load(dmaps + entry, valid, 0.0)
        ds = p * (dp - tl.sum(p * dp, 1)[:, None])
        tl.store(dbias + pair, tl.where(valid, ds, 0.0), square)
        scaled = (ds * scale).to(tl.bfloat16)
        dq = tl.dot(scaled, k)
        dk = tl.dot(tl.trans(scaled), q)
        partial = sums + (pid % 256) * 512
        qgrad = _pullback(dq, qw, qz, qi, c, s, partial, rows).to(tl.bfloat16)
        kgrad = _pullback(dk, kw, kz, ki, c, s, partial + 64, rows).to(tl.bfloat16)
        tl.atomic_add(proj, tl.sum(qgrad.to(tl.float32), 0), sem="relaxed")
        tl.atomic_add(proj + 128, tl.sum(kgrad.to(tl.float32), 0), sem="relaxed")
        tl.store(dqkv + ix, qgrad, live[:, None])
        tl.store(dqkv + ix + heads * 32, kgrad, live[:, None])


def _launch(
    qkv,
    offsets,
    cos,
    sin,
    bias,
    affine,
    seed,
    drop,
    eps,
    out,
    grad=None,
    dqkv=None,
    dbias=None,
    sums=None,
    maps=None,
    dmaps=None,
):
    heads, beats, width, _ = bias.shape
    with torch.cuda.device(qkv.device):
        _attention[(beats * heads,)](
            qkv, offsets, cos, sin, bias, affine, out, grad, dqkv, dbias, sums, int(seed), drop,
            eps, maps, dmaps, beats, heads, width, 16 if width <= 16 else 32, drop > 0,
            grad is not None, num_warps=1,
        )  # fmt: skip


@torch.library.custom_op("lynx_ecg::beat_attention", mutates_args=())
def beat_attention(
    x: Tensor,
    weight: Tensor,
    linear_bias: Tensor,
    offsets: Tensor,
    cos: Tensor,
    sin: Tensor,
    bias: Tensor,
    affine: Tensor,
    drop: float,
    eps: float,
    export: bool,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    if x.size(0) >= 524288 and not export:
        qkv = _node_buffer(x, 384)
        torch.addmm(linear_bias, x, weight.t(), out=qkv)
    else:
        qkv = torch.addmm(linear_bias, x, weight.t())
    out = _node_buffer(x, 128)
    heads, beats, width, _ = bias.shape
    maps = affine.new_empty((beats, heads, width, width) if export else (0,))
    seed = _seed(drop)
    _launch(
        qkv, offsets, cos, sin, bias, affine, seed, drop, eps, out, maps=maps if export else None
    )
    return out, maps, seed, qkv


@beat_attention.register_fake
def _attn_fake(x, weight, linear_bias, offsets, cos, sin, bias, affine, drop, eps, export):
    heads, beats, width, _ = bias.shape
    maps = affine.new_empty((beats, heads, width, width) if export else (0,))
    return (
        torch.empty_like(x),
        maps,
        torch.empty(1, dtype=torch.long, device="cpu"),
        x.new_empty((x.size(0), 384)),
    )


@torch.library.custom_op("lynx_ecg::beat_attention_backward", mutates_args=())
def _backward_op(
    grad: Tensor,
    dmaps: Tensor | None,
    qkv: Tensor,
    offsets: Tensor,
    cos: Tensor,
    sin: Tensor,
    bias: Tensor,
    affine: Tensor,
    seed: Tensor,
    drop: float,
    eps: float,
) -> tuple[Tensor, Tensor, Tensor]:
    dqkv = torch.empty_like(qkv)
    dbias = torch.empty_like(bias)
    sums = affine.new_zeros((256, 512))
    _launch(
        qkv,
        offsets,
        cos,
        sin,
        bias,
        affine,
        seed,
        drop,
        eps,
        None,
        grad,
        dqkv,
        dbias,
        sums,
        dmaps=dmaps,
    )
    return dqkv, dbias, sums.sum(0)


@_backward_op.register_fake
def _(grad, dmaps, qkv, offsets, cos, sin, bias, affine, seed, drop, eps):
    return torch.empty_like(qkv), torch.empty_like(bias), affine.new_empty(512)


def _save(ctx, inputs, output):
    x, weight, _, *tensors, ctx.drop, ctx.eps, ctx.export = inputs
    ctx.set_materialize_grads(False)
    ctx.mark_non_differentiable(output[3])
    ctx.save_for_backward(x, weight, output[3], *tensors, output[2])


def _backward(ctx, grad, dmaps, _seed_grad, _qkv_grad):
    x, weight, *tensors = ctx.saved_tensors
    if grad is None:
        grad = torch.zeros_like(x)
    dm = dmaps.contiguous() if ctx.export and dmaps is not None else None
    dqkv, dbias, sums = _backward_op(grad.contiguous(), dm, *tensors, ctx.drop, ctx.eps)
    return (
        dqkv @ weight,
        dqkv.t() @ x,
        sums[128:].to(x.dtype),
        None,
        None,
        None,
        dbias,
        sums[:128].view(4, 32),
        None,
        None,
        None,
    )


beat_attention.register_autograd(_backward, setup_context=_save)


@triton.jit
def _norm(mid, eps):
    z = mid.to(tl.float32)
    z -= tl.sum(z, 1)[:, None] / 128
    inv = tl.rsqrt(tl.sum(z * z, 1) / 128 + eps)
    return z * inv[:, None], inv


@triton.jit
def _activation(x, w1, b1, r, col, seed, drop, dropout: tl.constexpr):
    d = tl.arange(0, 128)
    c = col * 64 + tl.arange(0, 64)
    wt = tl.load(w1 + d[:, None] + c[None, :] * 128)
    z = (tl.dot(x, wt) + tl.load(b1 + c)[None, :]).to(tl.bfloat16).to(tl.float32)
    cdf = _cdf(z)
    if dropout:
        factor = tl.where(_keep(seed, r, col, 256, 64, drop), 1.0 / (1.0 - drop), 0.0)
    else:
        factor = 1.0
    h = ((z * cdf).to(tl.bfloat16).to(tl.float32) * factor).to(tl.bfloat16)
    return h, z, cdf, factor


@triton.jit
def _project_mix(
    x,
    source,
    w1,
    b1,
    w2,
    b2,
    scale,
    w,
    b,
    out,
    norm,
    branch,
    size,
    seed,
    drop,
    eps,
    hidden_seed,
    hidden_drop,
    rows: tl.constexpr,
    dropout: tl.constexpr,
    hidden_dropout: tl.constexpr,
):
    r = tl.program_id(0) * rows + tl.arange(0, rows)
    d = tl.arange(0, 128)
    ix = r[:, None] * 128 + d[None, :]
    live = r[:, None] < size
    a = tl.load(source + ix, live, 0.0)
    if w1 is None:
        acc = tl.dot(a, tl.load(w2 + d[:, None] + d[None, :] * 128))
    else:
        acc = tl.full((rows, 128), 0.0, tl.float32)
        for col in tl.range(4, loop_unroll_factor=1, num_stages=1):
            h, _, _, _ = _activation(a, w1, b1, r, col, hidden_seed, hidden_drop, hidden_dropout)
            c = col * 64 + tl.arange(0, 64)
            wt = tl.load(w2 + c[:, None] + d[None, :] * 256)
            acc = tl.dot(h, wt, acc)
    y = (acc + tl.load(b2 + d)[None, :]).to(tl.bfloat16)
    if branch is not None:
        tl.store(branch + ix, y, live)
    gamma = tl.load(scale + d).to(tl.bfloat16)
    delta = y * gamma[None, :]
    if dropout:
        factor = tl.where(_keep(seed, r, 0, 128, 128, drop), 1.0 / (1.0 - drop), 0.0)
        delta = (delta.to(tl.float32) * factor).to(tl.bfloat16)
    mid = (tl.load(x + ix, live, 0.0) + delta).to(tl.bfloat16)
    tl.store(out + ix, mid, live)
    if w is not None:
        z, _ = _norm(mid, eps)
        tl.store(norm + ix, z * tl.load(w + d)[None, :] + tl.load(b + d)[None, :], live)


@triton.jit
def _mix_grad_kernel(
    proj,
    proj_bias,
    up,
    branch,
    scale,
    w,
    out,
    g,
    gn,
    dx,
    db,
    sums,
    size,
    seed,
    drop,
    eps,
    rows: tl.constexpr,
    dropout: tl.constexpr,
):
    pid = tl.program_id(0)
    r = pid * rows + tl.arange(0, rows)
    c = tl.arange(0, 128)
    ix = r[:, None] * 128 + c[None, :]
    live = r[:, None] < size
    if proj is not None:
        a = tl.load(branch + ix, live, 0.0)
        wt = tl.load(proj + c[:, None] + c[None, :] * 128)
        y = (tl.dot(a, wt) + tl.load(proj_bias + c)[None, :]).to(tl.bfloat16)
    else:
        y = tl.load(branch + ix, live, 0.0)
    gamma = tl.load(scale + c).to(tl.bfloat16)
    grad = tl.load(g + ix, live, 0.0).to(tl.bfloat16)
    partial = sums + (pid % 256) * 512 + c
    if w is not None:
        z, inv = _norm(tl.load(out + ix, live, 0.0), eps)
        if up is not None:
            acc = tl.full((rows, 128), 0.0, tl.float32)
            for i in tl.range(4, num_stages=1, loop_unroll_factor=1):
                k = i * 64 + tl.arange(0, 64)
                delta = tl.load(gn + r[:, None] * 256 + k[None, :], live, 0.0)
                upw = tl.load(up + k[:, None] * 128 + c[None, :])
                acc = tl.dot(delta, upw, acc)
            dy = acc.to(tl.bfloat16).to(tl.float32)
        else:
            dy = tl.load(gn + ix, live, 0.0).to(tl.float32)
        tl.atomic_add(partial + 256, tl.sum(dy * z, 0), sem="relaxed")
        tl.atomic_add(partial + 384, tl.sum(dy, 0), sem="relaxed")
        dz = dy * tl.load(w + c).to(tl.float32)[None, :]
        du = dz - tl.sum(dz, 1)[:, None] / 128 - z * (tl.sum(dz * z, 1)[:, None] / 128)
        grad += (du * inv[:, None]).to(tl.bfloat16)
    tl.store(dx + ix, grad, live)
    if dropout:
        factor = tl.where(_keep(seed, r, 0, 128, 128, drop), 1.0 / (1.0 - drop), 0.0)
        grad = (grad.to(tl.float32) * factor).to(tl.bfloat16)
    gy = (grad * gamma[None, :]).to(tl.bfloat16)
    tl.store(db + ix, gy, live)
    tl.atomic_add(partial, tl.sum((grad * y).to(tl.float32), 0), sem="relaxed")
    tl.atomic_add(partial + 128, tl.sum(gy.to(tl.float32), 0), sem="relaxed")


@triton.jit
def _hidden_grad(
    source,
    g,
    w1,
    b1,
    w2,
    dz,
    sums,
    size,
    seed,
    drop,
    rows: tl.constexpr,
    steps: tl.constexpr,
    dropout: tl.constexpr,
):
    pid = tl.program_id(0) // 8
    col = tl.program_id(0) % 8
    c = col * 32 + tl.arange(0, 32)
    d = tl.arange(0, 128)
    wt = tl.load(w2 + d[:, None] * 256 + c[None, :])
    up = tl.load(w1 + d[:, None] + c[None, :] * 128)
    bias = tl.load(b1 + c)
    dw1 = tl.full((32, 128), 0.0, tl.float32)
    dw2 = tl.full((128, 32), 0.0, tl.float32)
    db1 = tl.full((32,), 0.0, tl.float32)
    for step in tl.range(steps, num_stages=1, loop_unroll_factor=1):
        r = (step * (tl.num_programs(0) // 8) + pid) * rows + tl.arange(0, rows)
        ix = r[:, None] * 128 + d[None, :]
        live = r[:, None] < size
        x = tl.load(source + ix, live, 0.0)
        dy = tl.load(g + ix, live, 0.0)
        z = (tl.dot(x, up) + bias[None, :]).to(tl.bfloat16).to(tl.float32)
        if dropout:
            factor = tl.where(_keep(seed, r, col, 256, 32, drop), 1.0 / (1.0 - drop), 0.0)
        else:
            factor = 1.0
        cdf = _cdf(z)
        h = ((z * cdf).to(tl.bfloat16).to(tl.float32) * factor).to(tl.bfloat16)
        dh = (tl.dot(dy, wt).to(tl.bfloat16).to(tl.float32) * factor).to(tl.bfloat16)
        delta = (dh.to(tl.float32) * _gelu_grad(z, cdf)).to(tl.bfloat16)
        dw2 = tl.dot(tl.trans(dy), h, dw2)
        dw1 = tl.dot(tl.trans(delta), x, dw1)
        db1 += tl.sum(delta.to(tl.float32), 0)
        tl.store(dz + r[:, None] * 256 + c[None, :], delta, live)
    base = sums + pid * 65792
    tl.store(base + c[:, None] * 128 + d[None, :], dw1)
    tl.store(base + 32768 + d[:, None] * 256 + c[None, :], dw2)
    tl.store(base + 65536 + c, db1)


def _node_buffer(x, width, dtype=None, *, fake=False):
    n = x.size(0)
    if fake or n < 524288:
        return x.new_empty((n, width), dtype=dtype)
    capacity = triton.cdiv(n, 65536) * 65536
    return x.new_empty((capacity, width), dtype=dtype)[:n]


def _outputs(x, next_w, *, fake=False):
    out = _node_buffer(x, 128, x.dtype if next_w is not None else torch.float32, fake=fake)
    norm = _node_buffer(x, 128, fake=fake) if next_w is not None else x.new_empty(0)
    return (
        out,
        norm,
        _node_buffer(x, 128, fake=fake),
        _node_buffer(x, 128, fake=fake),
        _node_buffer(x, 128, fake=fake),
    )


@torch.library.custom_op("lynx_ecg::beat_residuals", mutates_args=())
def mix(
    x: Tensor,
    attn: Tensor,
    proj: Tensor,
    proj_bias: Tensor,
    attn_scale: Tensor,
    w: Tensor,
    b: Tensor,
    w1: Tensor,
    b1: Tensor,
    w2: Tensor,
    b2: Tensor,
    ffn_scale: Tensor,
    next_w: Tensor | None,
    next_b: Tensor | None,
    drop: float,
    hidden_drop: float,
    eps: float,
    next_eps: float,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    out, norm, mid, source, ff = _outputs(x, next_w)
    attn_seed, hidden_seed, ffn_seed = _seed(drop), _seed(hidden_drop), _seed(drop)
    n = x.size(0)
    grid = (triton.cdiv(n, 32),)
    with torch.cuda.device(x.device):
        _project_mix[grid](
            x, attn, None, None, proj, proj_bias, attn_scale, w, b, mid, source, None, n,
            int(attn_seed), drop, eps, 0, 0.0, 32, drop > 0, False, num_warps=4, num_stages=1,
        )  # fmt: skip
        _project_mix[grid](
            mid, source, w1, b1, w2, b2, ffn_scale, next_w, next_b, out, norm, ff, n,
            int(ffn_seed), drop, next_eps, int(hidden_seed), hidden_drop, 32, drop > 0, hidden_drop > 0,
            num_warps=4, num_stages=1,
        )  # fmt: skip
    return out, norm, mid, source, ff, attn_seed, hidden_seed, ffn_seed


@mix.register_fake
def _(
    x,
    attn,
    proj,
    proj_bias,
    attn_scale,
    w,
    b,
    w1,
    b1,
    w2,
    b2,
    ffn_scale,
    next_w,
    next_b,
    drop,
    hidden_drop,
    eps,
    next_eps,
):
    seed = torch.empty(1, dtype=torch.long, device="cpu")
    return *_outputs(x, next_w, fake=True), seed, torch.empty_like(seed), torch.empty_like(seed)


@torch.library.custom_op("lynx_ecg::beat_residuals_grad", mutates_args=())
def _mix_grad(
    g: Tensor,
    gn: Tensor | None,
    attn: Tensor,
    proj: Tensor,
    proj_bias: Tensor,
    attn_scale: Tensor,
    w: Tensor,
    w1: Tensor,
    b1: Tensor,
    w2: Tensor,
    ffn_scale: Tensor,
    next_w: Tensor | None,
    out: Tensor,
    mid: Tensor,
    source: Tensor,
    ff: Tensor,
    attn_seed: Tensor,
    hidden_seed: Tensor,
    ffn_seed: Tensor,
    drop: float,
    hidden_drop: float,
    eps: float,
    next_eps: float,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    n = source.size(0)
    grid = (triton.cdiv(n, 32),)
    dmid, dff = torch.empty_like(mid), torch.empty_like(ff)
    dx, dy = torch.empty_like(mid), torch.empty_like(attn)
    reductions = source.new_zeros((2, 256, 4, 128), dtype=torch.float32)
    dz = source.new_empty((n, 256))
    steps = min(40, triton.cdiv(n, 32))
    blocks = triton.cdiv(n, steps * 32)
    sums = source.new_empty((blocks, 65792), dtype=torch.float32)
    with torch.cuda.device(source.device):
        _mix_grad_kernel[grid](
            None, None, None, ff, ffn_scale, next_w, out, g, gn, dmid, dff, reductions[1],
            n, int(ffn_seed), drop, next_eps, 32, drop > 0, num_warps=4,
        )  # fmt: skip
        _hidden_grad[(blocks * 8,)](
            source, dff, w1, b1, w2, dz, sums, n, int(hidden_seed),
            hidden_drop, 32, steps, hidden_drop > 0, num_warps=4, num_stages=1,
        )  # fmt: skip
        dw1, dw2, db1 = sums.sum(0).split((32768, 32768, 256))
        _mix_grad_kernel[grid](
            proj, proj_bias, w1, attn, attn_scale, w, mid, dmid, dz, dx, dy, reductions[0],
            n, int(attn_seed), drop, eps, 32, drop > 0, num_warps=8, num_stages=1,
        )  # fmt: skip
        return (
            dx,
            dy @ proj,
            dy.t() @ attn,
            dw1.view_as(w1).to(w1.dtype),
            db1.to(b1.dtype),
            dw2.view_as(w2).to(w2.dtype),
            reductions.sum(1),
        )


@_mix_grad.register_fake
def _(
    g,
    gn,
    attn,
    proj,
    proj_bias,
    attn_scale,
    w,
    w1,
    b1,
    w2,
    ffn_scale,
    next_w,
    out,
    mid,
    source,
    ff,
    attn_seed,
    hidden_seed,
    ffn_seed,
    drop,
    hidden_drop,
    eps,
    next_eps,
):
    return (
        torch.empty_like(mid),
        torch.empty_like(attn),
        torch.empty_like(proj),
        torch.empty_like(w1),
        torch.empty_like(b1),
        torch.empty_like(w2),
        mid.new_empty((2, 4, 128), dtype=torch.float32),
    )


def _mix_save(ctx, inputs, output):
    _, attn, proj, proj_bias, attn_scale, w, _, w1, b1, w2, _, ffn_scale, next_w, _, *ctx.params = (
        inputs
    )
    ctx.mark_non_differentiable(*output[2:])
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(
        attn,
        proj,
        proj_bias,
        attn_scale,
        w,
        w1,
        b1,
        w2,
        ffn_scale,
        next_w,
        output[0],
        *output[2:],
    )


def _mix_backward(ctx, g, gn, *unused):
    saved = ctx.saved_tensors
    next_w, out = saved[9:11]
    if g is None:
        g = torch.zeros_like(out)
    if gn is None and next_w is not None:
        gn = torch.zeros_like(out)
    dx, da, dp, dw1, db1, dw2, sums = _mix_grad(
        g.contiguous(),
        gn.contiguous() if gn is not None else None,
        *saved,
        *ctx.params,
    )
    first, second = sums.unbind(0)
    dw, db = (second[2], second[3]) if next_w is not None else (None, None)
    return (
        dx,
        da,
        dp,
        first[1].to(dp.dtype),
        first[0],
        first[2],
        first[3],
        dw1,
        db1,
        dw2,
        second[1].to(dw2.dtype),
        second[0],
        dw,
        db,
        None,
        None,
        None,
        None,
    )


mix.register_autograd(_mix_backward, setup_context=_mix_save)
