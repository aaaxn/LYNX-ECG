"""Encodes the nodes of each beat with message passing, self-attention, both or neither."""

from __future__ import annotations

import math
from collections.abc import Iterator
from contextlib import contextmanager

import torch
from torch import Tensor, nn
from torch.nn import functional as F  # noqa: N812
from torch_geometric.nn import GINEConv

from lynx_ecg.config.training import BeatEncoderType

NUM_GEOMETRY_FEATURES = 3
# One small box of ECG paper is 40 ms, so slopes are in units of the normalized amplitude per box.
_BOX_SECONDS = 0.04
_MIN_SLOPE_SECONDS = 0.01


def _slope(dy: Tensor, dt: Tensor) -> Tensor:
    return torch.asinh(_BOX_SECONDS * dy / (dt + _MIN_SLOPE_SECONDS))


def node_geometry(x: Tensor, node_rpeak_t: Tensor, batch: Tensor) -> Tensor:
    """Slope to the previous node, slope to the next one, and log of the mean spacing, ``[N, 3]``."""
    y, t = x[:, 0].float(), node_rpeak_t.float()
    same = batch[1:] == batch[:-1]
    dt = (t[1:] - t[:-1]).clamp(min=1e-3)
    slope = _slope(y[1:] - y[:-1], dt)
    before = [F.pad(values * same, (1, 0)) for values in (slope, dt, same.float())]
    after = [F.pad(values * same, (0, 1)) for values in (slope, dt, same.float())]
    neighbors = before[2] + after[2]
    spacing = (before[1] + after[1]) / neighbors.clamp(min=1.0)
    return torch.stack([before[0], after[0], torch.log1p(spacing * 100.0)], dim=-1).to(x.dtype)


def _dense_layout(batch: Tensor, offsets: Tensor, width: int) -> tuple[Tensor, Tensor]:
    """Position of each node in its beat ``[N]``, and the used slots of each beat ``[S, K]``."""
    position = torch.arange(batch.numel(), device=batch.device) - offsets[batch]
    return position, torch.arange(width, device=batch.device) < offsets.diff()[:, None]


@torch.no_grad()
def _pair_codes(
    batch: Tensor, position: Tensor, valid: Tensor, edge_index: Tensor, edge_attr: Tensor
) -> Tensor:
    """Mark node pairs as neighbors (1), upper visibility (2), lower visibility (3) or no edge (0).

    An edge is upper if its slope is above the slope from its source to the next node. This gives
    the edges of the exact integer graphs, except when augmentation moves nearly collinear nodes.
    """
    source, target = edge_index
    i, j = position[source], position[target]
    is_next = j == i + 1
    code = is_next.to(torch.uint8)
    if edge_attr.size(-1) >= 2:
        edges = torch.arange(source.numel(), device=source.device)
        to_next = edges.new_full(batch.shape, -1)
        to_next.scatter_reduce_(0, source, torch.where(is_next, edges, -1), "amax")
        reference = to_next[source]
        dt, dy = edge_attr[:, :2].double().unbind(1)
        at = reference.clamp_min(0)
        above = dy * dt[at] - dy[at] * dt
        known = (j > i + 1) & (reference >= 0)
        code = torch.where(known & (above > 0), 2, code)
        code = torch.where(known & (above < 0), 3, code)
    codes = code.new_zeros((*valid.shape, valid.size(1)))
    codes[batch[source], i, j] = code
    return codes | codes.transpose(1, 2)


def _order_codes(valid: Tensor) -> Tensor:
    """The pair codes of consecutive nodes alone, which need no edges."""
    slots = torch.arange(valid.size(1), device=valid.device)
    is_next = (slots[:, None] - slots).abs() == 1
    return (is_next & valid[:, :, None] & valid[:, None, :]).to(torch.uint8)


def pair_features(t: Tensor, y: Tensor, valid: Tensor, codes: Tensor) -> Tensor:
    """Time gap, amplitude gap, slope and the three edge marks of each node pair, ``[S, K, K, 6]``."""
    dt, dy = (values[:, None, :] - values[:, :, None] for values in (t, y))
    both = (valid[:, :, None] & valid[:, None, :]).float()
    gaps = [value * both for value in (dt, dy, _slope(dy, dt.abs()))]
    return torch.stack([*gaps, *((codes == mark).float() for mark in (1, 2, 3))], dim=-1)


def _rotate(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Rotary embedding of continuous times, on the even and odd channels of ``x``."""
    even, odd = x.float()[..., 0::2], x.float()[..., 1::2]
    return torch.stack([even * cos - odd * sin, even * sin + odd * cos], dim=-1).flatten(-2)


class BeatLayer(nn.Module):
    """Self-attention if ``attention``, and a residual MLP. The caller adds the messages."""

    def __init__(
        self,
        channels: int,
        num_heads: int,
        attn_dropout: float,
        dropout: float,
        layerscale_init: float,
        ffn_mult: float,
        attention: bool,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.attn_dropout = attn_dropout
        if attention:
            self.norm_attn = nn.LayerNorm(channels)
            self.qkv = nn.Linear(channels, 3 * channels)
            self.norm_q = nn.LayerNorm(channels // num_heads)
            self.norm_k = nn.LayerNorm(channels // num_heads)
            self.out = nn.Linear(channels, channels)
            self.gamma_attn = nn.Parameter(torch.full((channels,), layerscale_init))
        hidden = max(round(channels * ffn_mult), 16)
        self.norm_ffn = nn.LayerNorm(channels)
        self.ffn = nn.Sequential(
            nn.Linear(channels, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, channels)
        )
        self.gamma_ffn = nn.Parameter(torch.full((channels,), layerscale_init))
        self.dropout = nn.Dropout(dropout)

    def attend(
        self, dense: Tensor, cos: Tensor, sin: Tensor, bias: Tensor, valid: Tensor, export: bool
    ) -> tuple[Tensor, Tensor | None]:
        """Attention between the nodes of each beat of ``dense`` ``[S, K, H]``."""
        s, k, h = dense.shape
        qkv = self.qkv(self.norm_attn(dense)).view(s, k, 3, self.num_heads, h // self.num_heads)
        query, key, value = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        query = _rotate(self.norm_q(query), cos, sin).to(value.dtype)
        key = _rotate(self.norm_k(key), cos, sin).to(value.dtype)
        dropout = self.attn_dropout if self.training else 0.0
        weights = None
        if export:
            scores = query.float() @ key.float().transpose(-2, -1) / math.sqrt(query.size(-1))
            weights = (scores + bias.float()).softmax(-1) * valid[:, None, :, None]
        out = F.scaled_dot_product_attention(
            query, key, value, attn_mask=bias.to(value.dtype), dropout_p=dropout
        )
        out = self.out(out.transpose(1, 2).reshape(s, k, h))
        return self.dropout(self.gamma_attn.to(out.dtype) * out), weights

    def feed_forward(self, h: Tensor) -> Tensor:
        out = self.ffn(self.norm_ffn(h))
        return h + self.dropout(self.gamma_ffn.to(out.dtype) * out)

    def run_kernels(
        self,
        normalized: Tensor,
        local: Tensor,
        offsets: Tensor,
        cos: Tensor,
        sin: Tensor,
        bias: Tensor,
        export: bool,
        next_norm: nn.LayerNorm | None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """``attend`` and ``feed_forward`` on the GPU, without padding the beats.

        ``normalized`` is the normalized input of this layer. Also returns that of the next one.
        """
        from lynx_ecg.model.attention_kernels import beat_attention, mix

        dtype = local.dtype
        norms = [self.norm_q.weight, self.norm_q.bias, self.norm_k.weight, self.norm_k.bias]
        attended, weights, _, _ = beat_attention(
            normalized.to(dtype),
            self.qkv.weight.to(dtype),
            self.qkv.bias.to(dtype),
            offsets,
            cos,
            sin,
            bias,
            torch.stack(norms).float(),
            self.attn_dropout if self.training else 0.0,
            self.norm_q.eps,
            export,
        )
        first, _, hidden_dropout, second = self.ffn
        out, next_normalized, *_ = mix(
            local,
            attended,
            self.out.weight.to(dtype),
            self.out.bias.to(dtype),
            self.gamma_attn,
            self.norm_ffn.weight,
            self.norm_ffn.bias,
            first.weight.to(dtype),
            first.bias.to(dtype),
            second.weight.to(dtype),
            second.bias.to(dtype),
            self.gamma_ffn,
            next_norm and next_norm.weight,
            next_norm and next_norm.bias,
            self.dropout.p if self.training else 0.0,
            hidden_dropout.p if self.training else 0.0,
            self.norm_ffn.eps,
            next_norm.eps if next_norm is not None else 0.0,
        )
        return out, next_normalized, weights


class BeatGraphEncoder(nn.Module):
    """Message passing, self-attention or both in parallel, with a residual MLP in each layer.

    ``attention`` alone takes the neighbors from the node order, so the edges do not change it.
    """

    rope_freqs: Tensor

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        mlp_hidden: int,
        num_layers: int,
        edge_dim: int,
        num_heads: int,
        dropout: float,
        attn_dropout: float | None,
        layerscale_init: float,
        ffn_mult: float,
        encoder: BeatEncoderType,
    ) -> None:
        super().__init__()
        self.message_passing = encoder in ("graph_attention", "graph")
        self.attention = encoder in ("graph_attention", "attention")
        self.num_heads = num_heads
        self.input_proj = nn.Linear(in_channels, hidden_channels)
        self.convs, self.norms = nn.ModuleList(), nn.ModuleList()
        self.gps_layers = nn.ModuleList()
        for _ in range(num_layers):
            if self.message_passing:
                mlp = nn.Sequential(
                    nn.Linear(hidden_channels, mlp_hidden),
                    nn.ReLU(),
                    nn.Linear(mlp_hidden, hidden_channels),
                )
                self.convs.append(GINEConv(mlp, train_eps=True, edge_dim=edge_dim))
                self.norms.append(nn.LayerNorm(hidden_channels))
            self.gps_layers.append(
                BeatLayer(
                    hidden_channels,
                    num_heads,
                    dropout if attn_dropout is None else attn_dropout,
                    dropout,
                    layerscale_init,
                    ffn_mult,
                    self.attention,
                )
            )
        if self.attention:
            self.pair_bias_mlp = nn.Sequential(
                nn.Linear(6, 16), nn.GELU(), nn.Linear(16, num_layers * num_heads)
            )
        channels = hidden_channels // num_heads // 2
        frequencies = math.pi * torch.logspace(0.0, math.log10(200.0), channels)
        self.register_buffer("rope_freqs", frequencies, persistent=False)
        self.dropout = nn.Dropout(dropout)

        sizes = (hidden_channels, mlp_hidden)
        self.has_message_kernels = edge_dim == 2 and all(
            size >= 16 and size.bit_count() == 1 for size in sizes
        )
        ffn_hidden = self.gps_layers[0].ffn[0].out_features
        self.has_attention_kernels = (hidden_channels, num_heads, num_layers, ffn_hidden) == (
            128,
            4,
            3,
            256,
        )
        self._code_edge_attr: Tensor | None = None

    @contextmanager
    def fixed_pair_codes(self, edge_attr: Tensor) -> Iterator[None]:
        """Take the pair codes from ``edge_attr`` while the model gets other edge attributes.

        The model may get several copies of the graphs behind ``edge_attr`` in one batch.
        """
        previous, self._code_edge_attr = self._code_edge_attr, edge_attr.detach()
        try:
            yield
        finally:
            self._code_edge_attr = previous

    def _add_messages(self, h: Tensor, layer: int, edge_index, edge_attr, graph) -> Tensor:
        if not self.message_passing:
            return h
        conv, norm = self.convs[layer], self.norms[layer]
        if graph is None:
            return norm(h + self.dropout(conv(h, edge_index, edge_attr=edge_attr)))
        from lynx_ecg.model.message_kernels import gine_block

        dropout = self.dropout.p if self.training else 0.0
        return gine_block(h, graph, conv.lin, conv.eps, conv.nn[0], conv.nn[2], norm, dropout)

    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        edge_attr: Tensor,
        *,
        batch: Tensor,
        num_graphs: int,
        node_rpeak_t: Tensor,
        max_beat_nodes: int | None = None,
        return_attention: bool = False,
    ) -> tuple[Tensor, list[Tensor]]:
        """Return the node embeddings ``[N, H]`` and, if asked, the attention of each layer.

        The first input feature is the amplitude. ``max_beat_nodes`` saves a wait for the GPU.
        """
        h = self.input_proj(x)
        on_kernels = x.is_cuda and not edge_attr.requires_grad
        graph = None
        if self.message_passing and on_kernels and self.has_message_kernels:
            from lynx_ecg.model.message_kernels import build_message_graph

            graph = build_message_graph(edge_index, edge_attr, x.size(0))
        maps: list[Tensor] = []
        if not self.attention:
            for i, layer in enumerate(self.gps_layers):
                h = layer.feed_forward(self._add_messages(h, i, edge_index, edge_attr, graph))
            return h.float(), maps

        bounds = torch.arange(num_graphs + 1, device=batch.device, dtype=batch.dtype)
        offsets = torch.searchsorted(batch.contiguous(), bounds)
        width = max_beat_nodes or int(offsets.diff().max())
        position, valid = _dense_layout(batch, offsets, width)
        if self.message_passing:
            code_attr = edge_attr
            if self._code_edge_attr is not None:
                copies = edge_index.size(1) // self._code_edge_attr.size(0)
                code_attr = self._code_edge_attr.repeat(copies, 1)
            codes = _pair_codes(batch, position, valid, edge_index, code_attr)
        else:
            codes = _order_codes(valid)

        t, y = node_rpeak_t.float(), x[:, 0].float()
        if (
            on_kernels
            and self.has_attention_kernels
            and (graph is not None or not self.message_passing)
            and width <= 32
            and torch.is_autocast_enabled("cuda")
            and h.dtype == torch.bfloat16
            and not (return_attention and self.training)
            and not (t.requires_grad or y.requires_grad)
        ):
            from lynx_ecg.model.attention_kernels import pair_bias

            first, _, second = self.pair_bias_mlp
            biases = pair_bias(
                t.contiguous(),
                y.contiguous(),
                offsets,
                codes.contiguous(),
                first.weight,
                first.bias,
                second.weight,
                second.bias,
            )
            angles = t[:, None] * self.rope_freqs
            cos, sin = angles.cos().contiguous(), angles.sin().contiguous()
            norms = [layer.norm_attn for layer in self.gps_layers]
            normalized = norms[0](h)
            for i, (layer, bias, following) in enumerate(
                zip(self.gps_layers, biases, [*norms[1:], None], strict=True)
            ):
                local = self._add_messages(h, i, edge_index, edge_attr, graph)
                h, normalized, weights = layer.run_kernels(
                    normalized, local, offsets, cos, sin, bias, return_attention, following
                )
                if return_attention:
                    maps.append(weights)
            return h.float(), maps

        dense_t, dense_y = t.new_zeros(valid.shape), y.new_zeros(valid.shape)
        dense_t[batch, position], dense_y[batch, position] = t, y
        biases = self.pair_bias_mlp(pair_features(dense_t, dense_y, valid, codes))
        biases = biases.view(num_graphs, width, width, len(self.gps_layers), self.num_heads)
        hidden = ~valid[:, None, None, :]
        angles = dense_t[:, None, :, None] * self.rope_freqs
        cos, sin = angles.cos(), angles.sin()
        for i, layer in enumerate(self.gps_layers):
            local = self._add_messages(h, i, edge_index, edge_attr, graph)
            dense = h.new_zeros((num_graphs, width, h.size(1)))
            dense[batch, position] = h
            bias = biases[:, :, :, i].permute(0, 3, 1, 2).masked_fill(hidden, -torch.inf)
            attended, weights = layer.attend(dense, cos, sin, bias, valid, return_attention)
            h = layer.feed_forward(local + attended[batch, position].to(local.dtype))
            if weights is not None:
                maps.append(weights)
        return h.float(), maps


class PointwiseEncoder(nn.Module):
    """A residual MLP on each node, which never sees the other nodes of the beat."""

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        mlp_hidden: int,
        num_layers: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.input_proj = nn.Linear(in_channels, hidden_channels)
        self.blocks = nn.ModuleList(
            nn.Sequential(
                nn.LayerNorm(hidden_channels),
                nn.Linear(hidden_channels, mlp_hidden),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(mlp_hidden, hidden_channels),
            )
            for _ in range(num_layers)
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor, *graph_inputs, **options) -> tuple[Tensor, list[Tensor]]:
        h = self.input_proj(x)
        for block in self.blocks:
            h = h + self.dropout(block(h))
        return h.float(), []
