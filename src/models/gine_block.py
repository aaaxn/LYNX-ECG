"""One GINE block of the beat encoder in Triton kernels for CUDA.

A block of :class:`models.subgraph_encoder.SubgraphEncoder` is

    z[i]  = (1 + eps) * h[i] + sum over edges j -> i of relu(h[j] + W a[j -> i] + b)
    y     = W2 relu(W1 z + b1) + b2
    h'[i] = LayerNorm(h[i] + dropout(y[i]))

PyG and autograd compute it with per-edge tensors of shape ``[E, C]`` (a
gather, the edge linear, the sum with ReLU, a scatter) and with one pass over
``[N, C]`` or ``[N, 2C]`` memory for each pointwise operation. On this model
``E`` is about three times ``N``, and a step is bound by memory traffic, not
by arithmetic. The kernels here read ``h`` through the edge list, write only
node tensors, and do each group of pointwise operations in one pass. Each ReLU
of the MLP runs inside the kernel of the matrix product next to it.

All kernel arithmetic is float32, whatever the storage type of a tensor. Under
CUDA autocast the kernels store ``z``, ``relu(.)``, ``y`` and ``h'`` as
bfloat16. Autocast returns ``h'`` from ``LayerNorm`` as float32, so here the
input of the next block has bfloat16 rounding that the PyG path does not have.

Dropout takes its seed from the CPU generator of torch, one draw for each block
call. ``torch.manual_seed`` thus makes a run repeatable, but the masks are not
the masks of the PyG path for the same seed.

The kernels give no gradient for the edge attributes.
"""

from __future__ import annotations

from typing import NamedTuple

import torch
import triton
import triton.language as tl
from torch import Tensor

# Rows that one kernel program handles in sequence, and warps per program. Measured on
# an RTX PRO 4500 with batches of 128 exams; the kernels are correct for any value.
MESSAGE_ROWS, MESSAGE_WARPS = 4, 2
BACKWARD_ROWS, BACKWARD_WARPS = 32, 1
NORM_ROWS, NORM_BACKWARD_ROWS, NORM_WARPS = 16, 64, 1
LINEAR_ROWS, LINEAR_WARPS = 128, 8
LINEAR_BACKWARD_ROWS, LINEAR_BACKWARD_WARPS = 64, 8
# The two operands of a matrix product stay in the shared memory of one program. The
# bfloat16 shapes above use this many bytes. Other types get half, which leaves room for
# the different layout of a product without tensor cores.
SHARED_BYTES = 98304


class MessageGraph(NamedTuple):
    """Edge list of one batch in the two orders the kernels read.

    ``in_*`` lists, for each destination node, its source nodes (forward pass).
    ``out_*`` lists, for each source node, its destination nodes (backward pass).
    """

    in_ptr: Tensor
    in_src: Tensor
    in_attr: Tensor
    out_ptr: Tensor
    out_dst: Tensor
    out_attr: Tensor


def build_message_graph(edge_index: Tensor, edge_attr: Tensor, num_nodes: int) -> MessageGraph:
    """Sort the edges of ``edge_index`` for the kernels.

    The kernels read node memory at the indices without a check. An index outside
    ``[0, num_nodes)`` thus stops the process with a CUDA device-side assertion.
    """
    torch._assert_async(
        ((edge_index >= 0) & (edge_index < num_nodes)).all(),
        "edge_index has a node index outside [0, num_nodes)",
    )
    src, dst = edge_index[0], edge_index[1]
    bounds = torch.arange(num_nodes + 1, dtype=torch.int32, device=edge_index.device)
    attr = edge_attr.to(torch.float32)
    # A sort of 32-bit keys takes half the time of a sort of 64-bit keys.
    dst_sorted, by_dst = torch.sort(dst.to(torch.int32), stable=True)
    src_sorted, by_src = torch.sort(src.to(torch.int32), stable=True)
    return MessageGraph(
        in_ptr=torch.searchsorted(dst_sorted, bounds),
        in_src=src[by_dst],
        in_attr=attr[by_dst].contiguous(),
        out_ptr=torch.searchsorted(src_sorted, bounds),
        out_dst=dst[by_src],
        out_attr=attr[by_src].contiguous(),
    )


@triton.jit
def _message_sum_kernel(
    h_ptr,
    z_ptr,
    in_ptr,
    in_src,
    in_attr,
    w_ptr,
    b_ptr,
    eps_ptr,
    num_nodes,
    channels: tl.constexpr,
    rows: tl.constexpr,
):
    c = tl.arange(0, channels)
    w0 = tl.load(w_ptr + 2 * c).to(tl.float32)
    w1 = tl.load(w_ptr + 2 * c + 1).to(tl.float32)
    bias = tl.load(b_ptr + c).to(tl.float32)
    scale = 1.0 + tl.load(eps_ptr).to(tl.float32)
    first = tl.program_id(0).to(tl.int64) * rows
    last = tl.minimum(first + rows, num_nodes)
    for n in range(first, last):
        start = tl.load(in_ptr + n)
        end = tl.load(in_ptr + n + 1)
        acc = scale * tl.load(h_ptr + n * channels + c).to(tl.float32)
        for e in range(start, end):
            j = tl.load(in_src + e)
            a0 = tl.load(in_attr + 2 * e)
            a1 = tl.load(in_attr + 2 * e + 1)
            hj = tl.load(h_ptr + j * channels + c).to(tl.float32)
            message = hj + a0 * w0 + a1 * w1 + bias
            acc += tl.maximum(message, 0.0, propagate_nan=tl.PropagateNan.ALL)
        tl.store(z_ptr + n * channels + c, acc.to(z_ptr.dtype.element_ty))


@triton.jit
def _message_sum_backward_kernel(
    gz_ptr,
    gu_ptr,
    h_ptr,
    gh_ptr,
    partial_ptr,
    out_ptr,
    out_dst,
    out_attr,
    w_ptr,
    b_ptr,
    eps_ptr,
    num_nodes,
    channels: tl.constexpr,
    rows: tl.constexpr,
):
    """``gh = gu + (1 + eps) gz + sum over edges j -> i of gz[i] where the message was not <= 0``.

    ``partial`` receives, for each program, the sums that give the gradients of
    ``W`` (two columns), ``b`` and ``eps``.
    """
    c = tl.arange(0, channels)
    w0 = tl.load(w_ptr + 2 * c).to(tl.float32)
    w1 = tl.load(w_ptr + 2 * c + 1).to(tl.float32)
    bias = tl.load(b_ptr + c).to(tl.float32)
    scale = 1.0 + tl.load(eps_ptr).to(tl.float32)
    sum_w0 = tl.zeros([channels], dtype=tl.float32)
    sum_w1 = tl.zeros([channels], dtype=tl.float32)
    sum_b = tl.zeros([channels], dtype=tl.float32)
    sum_eps = tl.zeros([channels], dtype=tl.float32)
    pid = tl.program_id(0).to(tl.int64)
    first = pid * rows
    last = tl.minimum(first + rows, num_nodes)
    for n in range(first, last):
        start = tl.load(out_ptr + n)
        end = tl.load(out_ptr + n + 1)
        hj = tl.load(h_ptr + n * channels + c).to(tl.float32)
        gj = tl.load(gz_ptr + n * channels + c).to(tl.float32)
        acc = tl.zeros([channels], dtype=tl.float32)
        for e in range(start, end):
            i = tl.load(out_dst + e)
            a0 = tl.load(out_attr + 2 * e)
            a1 = tl.load(out_attr + 2 * e + 1)
            gi = tl.load(gz_ptr + i * channels + c).to(tl.float32)
            ge = tl.where(hj + a0 * w0 + a1 * w1 + bias <= 0.0, 0.0, gi)
            acc += ge
            sum_w0 += ge * a0
            sum_w1 += ge * a1
        sum_b += acc
        sum_eps += gj * hj
        gh = tl.load(gu_ptr + n * channels + c).to(tl.float32) + scale * gj + acc
        tl.store(gh_ptr + n * channels + c, gh.to(gh_ptr.dtype.element_ty))
    base = partial_ptr + pid * 4 * channels
    tl.store(base + c, sum_w0)
    tl.store(base + channels + c, sum_w1)
    tl.store(base + 2 * channels + c, sum_b)
    tl.store(base + 3 * channels + c, sum_eps)


@triton.jit
def _residual_norm_kernel(
    h_ptr,
    y_ptr,
    out_ptr,
    gamma_ptr,
    beta_ptr,
    num_nodes,
    seed,
    drop_p,
    norm_eps,
    channels: tl.constexpr,
    rows: tl.constexpr,
    dropout: tl.constexpr,
):
    c = tl.arange(0, channels)
    gamma = tl.load(gamma_ptr + c).to(tl.float32)
    beta = tl.load(beta_ptr + c).to(tl.float32)
    first = tl.program_id(0).to(tl.int64) * rows
    last = tl.minimum(first + rows, num_nodes)
    for n in range(first, last):
        idx = n * channels + c
        y = tl.load(y_ptr + idx).to(tl.float32)
        if dropout:
            keep = tl.rand(seed, idx.to(tl.int32)) >= drop_p
            y = tl.where(keep, y / (1.0 - drop_p), 0.0)
        u = tl.load(h_ptr + idx).to(tl.float32) + y
        d = u - tl.sum(u, axis=0) / channels
        rstd = tl.rsqrt(tl.sum(d * d, axis=0) / channels + norm_eps)
        tl.store(out_ptr + idx, (d * rstd * gamma + beta).to(out_ptr.dtype.element_ty))


@triton.jit
def _residual_norm_backward_kernel(
    g_ptr,
    h_ptr,
    y_ptr,
    gu_ptr,
    gy_ptr,
    partial_ptr,
    gamma_ptr,
    num_nodes,
    seed,
    drop_p,
    norm_eps,
    channels: tl.constexpr,
    rows: tl.constexpr,
    dropout: tl.constexpr,
    split: tl.constexpr,
):
    """Gradients of ``LayerNorm(h + dropout(y))``: ``gu`` for ``h``, ``gy`` for ``y``.

    The kernel computes the normalization statistics again from ``h`` and ``y``
    and draws the same dropout mask from ``seed``. ``partial`` receives, for each
    program, the sums that give the gradients of ``gamma``, ``beta`` and of the
    bias that produced ``y``.
    """
    c = tl.arange(0, channels)
    gamma = tl.load(gamma_ptr + c).to(tl.float32)
    sum_gamma = tl.zeros([channels], dtype=tl.float32)
    sum_beta = tl.zeros([channels], dtype=tl.float32)
    sum_gy = tl.zeros([channels], dtype=tl.float32)
    pid = tl.program_id(0).to(tl.int64)
    first = pid * rows
    last = tl.minimum(first + rows, num_nodes)
    for n in range(first, last):
        idx = n * channels + c
        y = tl.load(y_ptr + idx).to(tl.float32)
        keep_scale = tl.full([channels], 1.0, dtype=tl.float32)
        if dropout:
            keep = tl.rand(seed, idx.to(tl.int32)) >= drop_p
            keep_scale = tl.where(keep, 1.0 / (1.0 - drop_p), 0.0)
        u = tl.load(h_ptr + idx).to(tl.float32) + y * keep_scale
        d = u - tl.sum(u, axis=0) / channels
        rstd = tl.rsqrt(tl.sum(d * d, axis=0) / channels + norm_eps)
        xhat = d * rstd
        g = tl.load(g_ptr + idx).to(tl.float32)
        sum_gamma += g * xhat
        sum_beta += g
        gx = g * gamma
        gu = gx - tl.sum(gx, axis=0) / channels - xhat * (tl.sum(gx * xhat, axis=0) / channels)
        gu = gu * rstd
        gy = gu * keep_scale
        sum_gy += gy
        if split:
            tl.store(gu_ptr + idx, gu.to(gu_ptr.dtype.element_ty))
        tl.store(gy_ptr + idx, gy.to(gy_ptr.dtype.element_ty))
    base = partial_ptr + pid * 3 * channels
    tl.store(base + c, sum_gamma)
    tl.store(base + channels + c, sum_beta)
    tl.store(base + 2 * channels + c, sum_gy)


@triton.jit
def _linear_relu_kernel(
    x_ptr,
    w_ptr,
    b_ptr,
    out_ptr,
    num_rows,
    width_in: tl.constexpr,
    width_out: tl.constexpr,
    rows: tl.constexpr,
    cols: tl.constexpr,
):
    """``out = relu(x @ w.T + b)`` for ``x [num_rows, width_in]`` and ``w [width_out, width_in]``."""
    r = tl.program_id(0).to(tl.int64) * rows + tl.arange(0, rows)
    k = tl.arange(0, width_in)
    n = tl.program_id(1) * cols + tl.arange(0, cols)
    in_range = r[:, None] < num_rows
    x = tl.load(x_ptr + r[:, None] * width_in + k[None, :], mask=in_range, other=0.0)
    w = tl.load(w_ptr + n[None, :] * width_in + k[:, None])
    acc = tl.dot(x, w, out_dtype=tl.float32, input_precision="ieee")
    acc += tl.load(b_ptr + n).to(tl.float32)[None, :]
    acc = tl.maximum(acc, 0.0, propagate_nan=tl.PropagateNan.ALL)
    out = out_ptr + r[:, None] * width_out + n[None, :]
    tl.store(out, acc.to(out_ptr.dtype.element_ty), mask=in_range)


@triton.jit
def _linear_backward_relu_kernel(
    g_ptr,
    w_ptr,
    a_ptr,
    out_ptr,
    partial_ptr,
    num_rows,
    width_in: tl.constexpr,
    width_out: tl.constexpr,
    rows: tl.constexpr,
    cols: tl.constexpr,
):
    """``out = g @ w``, or zero where ``a <= 0``, for ``w [width_in, width_out]``.

    This is the gradient of the input of ``relu`` when ``a`` is its output and
    ``g`` the gradient of the linear layer that reads ``a``. ``partial`` receives
    the column sums of ``out`` for each program.
    """
    pid = tl.program_id(0).to(tl.int64)
    r = pid * rows + tl.arange(0, rows)
    k = tl.arange(0, width_in)
    n = tl.program_id(1) * cols + tl.arange(0, cols)
    in_range = r[:, None] < num_rows
    g = tl.load(g_ptr + r[:, None] * width_in + k[None, :], mask=in_range, other=0.0)
    w = tl.load(w_ptr + k[:, None] * width_out + n[None, :])
    a = tl.load(a_ptr + r[:, None] * width_out + n[None, :], mask=in_range, other=0.0)
    acc = tl.where(a <= 0.0, 0.0, tl.dot(g, w, out_dtype=tl.float32, input_precision="ieee"))
    out = out_ptr + r[:, None] * width_out + n[None, :]
    tl.store(out, acc.to(out_ptr.dtype.element_ty), mask=in_range)
    tl.store(partial_ptr + pid * width_out + n, tl.sum(acc, axis=0))


def _programs(num_nodes: int, rows: int) -> int:
    return -(-num_nodes // rows)


def _product_blocks(
    rows: int, width_in: int, width_out: int, dtype: torch.dtype
) -> tuple[int, int]:
    """Rows and output columns of one matrix-product program that fit in shared memory."""
    cols = width_out
    budget = SHARED_BYTES if dtype == torch.bfloat16 else SHARED_BYTES // 2
    while (rows + cols) * width_in * dtype.itemsize > budget and max(rows, cols) > 16:
        if cols >= rows:
            cols //= 2
        else:
            rows //= 2
    return rows, cols


@torch.library.custom_op("lynx_ecg::gine_block", mutates_args=())
def _gine_block(
    h: Tensor,
    in_ptr: Tensor,
    in_src: Tensor,
    in_attr: Tensor,
    out_ptr: Tensor,
    out_dst: Tensor,
    out_attr: Tensor,
    edge_weight: Tensor,
    edge_bias: Tensor,
    eps: Tensor,
    weight1: Tensor,
    bias1: Tensor,
    weight2: Tensor,
    bias2: Tensor,
    gamma: Tensor,
    beta: Tensor,
    drop_p: float,
    norm_eps: float,
    work_dtype: torch.dtype,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Return ``(h', z, relu(W1 z + b1), y, seed)``. The backward pass reads the last four."""
    with torch.cuda.device(h.device):
        num_nodes, channels = h.shape
        z = torch.empty((num_nodes, channels), dtype=work_dtype, device=h.device)
        _message_sum_kernel[(_programs(num_nodes, MESSAGE_ROWS),)](
            h, z, in_ptr, in_src, in_attr, edge_weight, edge_bias, eps, num_nodes,
            channels=channels, rows=MESSAGE_ROWS, num_warps=MESSAGE_WARPS,
        )  # fmt: skip
        hidden = weight1.shape[0]
        a = torch.empty((num_nodes, hidden), dtype=work_dtype, device=h.device)
        rows, cols = _product_blocks(LINEAR_ROWS, channels, hidden, work_dtype)
        _linear_relu_kernel[(_programs(num_nodes, rows), hidden // cols)](
            z, weight1.to(work_dtype), bias1, a, num_nodes,
            width_in=channels, width_out=hidden, rows=rows, cols=cols, num_warps=LINEAR_WARPS,
        )  # fmt: skip
        y = torch.addmm(bias2.to(work_dtype), a, weight2.to(work_dtype).t())
        seed = torch.randint(0, 2**31 - 1, (1,))
        out = torch.empty((num_nodes, channels), dtype=work_dtype, device=h.device)
        _residual_norm_kernel[(_programs(num_nodes, NORM_ROWS),)](
            h, y, out, gamma, beta, num_nodes, int(seed), drop_p, norm_eps,
            channels=channels, rows=NORM_ROWS, dropout=drop_p > 0.0, num_warps=NORM_WARPS,
        )  # fmt: skip
        return out, z, a, y, seed


@_gine_block.register_fake
def _(h, in_ptr, in_src, in_attr, out_ptr, out_dst, out_attr, edge_weight, edge_bias, eps,
      weight1, bias1, weight2, bias2, gamma, beta, drop_p, norm_eps, work_dtype):  # fmt: skip
    return (
        h.new_empty(h.shape, dtype=work_dtype),
        h.new_empty(h.shape, dtype=work_dtype),
        h.new_empty((h.shape[0], weight1.shape[0]), dtype=work_dtype),
        h.new_empty(h.shape, dtype=work_dtype),
        torch.empty(1, dtype=torch.int64),
    )


@torch.library.custom_op("lynx_ecg::gine_block_backward", mutates_args=())
def _gine_block_backward(
    grad_out: Tensor,
    h: Tensor,
    z: Tensor,
    a: Tensor,
    y: Tensor,
    seed: Tensor,
    out_ptr: Tensor,
    out_dst: Tensor,
    out_attr: Tensor,
    edge_weight: Tensor,
    edge_bias: Tensor,
    eps: Tensor,
    weight1: Tensor,
    weight2: Tensor,
    gamma: Tensor,
    drop_p: float,
    norm_eps: float,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Gradients of ``h``, the edge linear (weight, bias), ``eps``, the MLP
    (weight1, bias1, weight2, bias2) and the LayerNorm (gamma, beta)."""
    with torch.cuda.device(h.device):
        num_nodes, channels = h.shape
        work = y.dtype
        gy = torch.empty_like(y)
        gu = torch.empty_like(h) if drop_p > 0.0 or h.dtype != y.dtype else gy
        programs = _programs(num_nodes, NORM_BACKWARD_ROWS)
        norm_sums = torch.empty((programs, 3, channels), dtype=torch.float32, device=h.device)
        _residual_norm_backward_kernel[(programs,)](
            grad_out, h, y, gu, gy, norm_sums, gamma, num_nodes, int(seed), drop_p, norm_eps,
            channels=channels, rows=NORM_BACKWARD_ROWS, dropout=drop_p > 0.0, split=gu is not gy,
            num_warps=NORM_WARPS,
        )  # fmt: skip
        norm_sums = norm_sums.sum(dim=0)
        grad_weight2 = torch.mm(gy.t(), a)
        ga = torch.empty_like(a)
        hidden = a.shape[1]
        rows, cols = _product_blocks(LINEAR_BACKWARD_ROWS, channels, hidden, work)
        programs = _programs(num_nodes, rows)
        relu_sums = torch.empty((programs, hidden), dtype=torch.float32, device=h.device)
        _linear_backward_relu_kernel[(programs, hidden // cols)](
            gy, weight2.to(work), a, ga, relu_sums, num_nodes,
            width_in=channels, width_out=hidden, rows=rows, cols=cols,
            num_warps=LINEAR_BACKWARD_WARPS,
        )  # fmt: skip
        grad_weight1 = torch.mm(ga.t(), z)
        gz = torch.mm(ga, weight1.to(work))
        grad_h = torch.empty_like(h)
        programs = _programs(num_nodes, BACKWARD_ROWS)
        edge_sums = torch.empty((programs, 4, channels), dtype=torch.float32, device=h.device)
        _message_sum_backward_kernel[(programs,)](
            gz, gu, h, grad_h, edge_sums, out_ptr, out_dst, out_attr, edge_weight, edge_bias, eps,
            num_nodes, channels=channels, rows=BACKWARD_ROWS, num_warps=BACKWARD_WARPS,
        )  # fmt: skip
        edge_sums = edge_sums.sum(dim=0)
        return (
            grad_h,
            edge_sums[:2].t().contiguous(),
            edge_sums[2].clone(),
            edge_sums[3].sum().reshape(eps.shape),
            grad_weight1.to(weight1.dtype),
            relu_sums.sum(dim=0),
            grad_weight2.to(weight2.dtype),
            norm_sums[2].clone(),
            norm_sums[0].clone(),
            norm_sums[1].clone(),
        )


@_gine_block_backward.register_fake
def _(grad_out, h, z, a, y, seed, out_ptr, out_dst, out_attr, edge_weight, edge_bias, eps,
      weight1, weight2, gamma, drop_p, norm_eps):  # fmt: skip
    return (
        torch.empty_like(h),
        torch.empty_like(edge_weight),
        torch.empty_like(edge_bias),
        torch.empty_like(eps),
        torch.empty_like(weight1),
        weight1.new_empty(weight1.shape[0]),
        torch.empty_like(weight2),
        weight2.new_empty(weight2.shape[0]),
        torch.empty_like(gamma),
        torch.empty_like(gamma),
    )


def _save_for_backward(ctx, inputs, output):
    (h, _, _, _, out_ptr, out_dst, out_attr, edge_weight, edge_bias, eps,
     weight1, _, weight2, _, gamma, _, drop_p, norm_eps, _) = inputs  # fmt: skip
    _, z, a, y, seed = output
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(
        h, z, a, y, seed, out_ptr, out_dst, out_attr, edge_weight, edge_bias, eps,
        weight1, weight2, gamma,
    )  # fmt: skip
    ctx.drop_p = drop_p
    ctx.norm_eps = norm_eps


def _backward(ctx, grad_out, grad_z, grad_a, grad_y, grad_seed):
    (grad_h, grad_edge_weight, grad_edge_bias, grad_eps, grad_weight1, grad_bias1,
     grad_weight2, grad_bias2, grad_gamma, grad_beta) = _gine_block_backward(
        grad_out.contiguous(), *ctx.saved_tensors, ctx.drop_p, ctx.norm_eps
    )  # fmt: skip
    return (
        grad_h, None, None, None, None, None, None, grad_edge_weight, grad_edge_bias, grad_eps,
        grad_weight1, grad_bias1, grad_weight2, grad_bias2, grad_gamma, grad_beta,
        None, None, None,
    )  # fmt: skip


_gine_block.register_autograd(_backward, setup_context=_save_for_backward)


def gine_block(
    h: Tensor,
    graph: MessageGraph,
    edge_linear: torch.nn.Linear,
    eps: Tensor,
    linear1: torch.nn.Linear,
    linear2: torch.nn.Linear,
    norm: torch.nn.LayerNorm,
    drop_p: float,
) -> Tensor:
    """``h'`` of the module docstring, for CUDA tensors. ``drop_p`` is 0 outside training."""
    work_dtype = torch.bfloat16 if torch.is_autocast_enabled("cuda") else torch.float32
    out, _, _, _, _ = _gine_block(
        h.contiguous(), *graph, edge_linear.weight, edge_linear.bias, eps,
        linear1.weight, linear1.bias, linear2.weight, linear2.bias, norm.weight, norm.bias,
        drop_p, norm.eps, work_dtype,
    )  # fmt: skip
    return out
