"""Parallel beat GINE and continuous-time attention with frozen Dual-NVG topology."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
from torch import Tensor
from torch.nn import functional as nn_func
from torch_geometric.nn import GINEConv, global_mean_pool

NODE_GEOM_FEATURE_DIM = 3
PAIRWISE_BIAS_DIM = 6
_ECG_BOX_SEC = 0.04
_SLOPE_DT_FLOOR_SEC = 0.01


def kernels_support(hidden_channels: int, mlp_hidden: int, edge_dim: int) -> bool:
    """Sizes that :mod:`models.gine_block` can run (power-of-two >= 16, edge_dim == 2)."""
    sizes = (hidden_channels, mlp_hidden)
    return edge_dim == 2 and all(n >= 16 and n & (n - 1) == 0 for n in sizes)


def compute_node_geom_features(
    x: Tensor,
    node_rpeak_t: Tensor,
    batch: Tensor,
) -> Tensor:
    """One-sided slopes and log spacing for contiguous, time-ordered beats."""
    n = x.size(0)
    if n == 0:
        return x.new_empty((0, NODE_GEOM_FEATURE_DIM))
    if n == 1:
        return x.new_zeros((1, NODE_GEOM_FEATURE_DIM))

    y = x[:, 0].float()
    t = node_rpeak_t.float()
    same = batch[1:] == batch[:-1]
    dt_step = (t[1:] - t[:-1]).clamp(min=1e-3)
    slope_step = torch.asinh(_ECG_BOX_SEC * (y[1:] - y[:-1]) / (dt_step + _SLOPE_DT_FLOOR_SEC))

    zero1 = y.new_zeros((1,))
    slope_masked = torch.where(same, slope_step, zero1)
    dt_masked = torch.where(same, dt_step, zero1)
    same_f = same.float()

    slope_left = torch.cat([zero1, slope_masked], dim=0)
    slope_right = torch.cat([slope_masked, zero1], dim=0)
    dt_left = torch.cat([zero1, dt_masked], dim=0)
    dt_right = torch.cat([dt_masked, zero1], dim=0)
    cnt = torch.cat([zero1, same_f], dim=0) + torch.cat([same_f, zero1], dim=0)
    dt_mean = (dt_left + dt_right) / cnt.clamp(min=1.0)
    log_dt = torch.where(cnt > 0.0, torch.log1p(dt_mean * 100.0), zero1)

    return torch.stack([slope_left, slope_right, log_dt], dim=-1).to(x.dtype)


def _offsets(batch: Tensor, num_subgraphs: int) -> Tensor:
    bounds = torch.arange(num_subgraphs + 1, device=batch.device, dtype=batch.dtype)
    return torch.searchsorted(batch.contiguous(), bounds)


@torch.compiler.disable
def _layout(batch: Tensor, num_subgraphs: int) -> tuple[Tensor, int]:
    offsets = _offsets(batch, num_subgraphs)
    width = int(offsets.diff().max().item()) if num_subgraphs else 0
    return offsets, max(width, 1)


def _codes(batch, offsets, width, edge_index, edge_attr):
    """Classify intra-beat pairs into adjacent (1), upper-NVG (2), or lower-NVG (3).

    Inferred from ``edge_attr`` slopes: matches exact integer Dual-NVG on clean
    waveforms, while training-time amplitude jitter can flip near-collinear edges.
    """
    with torch.no_grad():
        pos = torch.arange(batch.numel(), device=batch.device) - offsets[batch]
        slots = torch.arange(width, device=batch.device)
        valid = slots[None, :] < offsets.diff()[:, None]

        src, dst = edge_index
        i, j = pos[src], pos[dst]
        adjacent = j == i + 1
        code = adjacent.to(torch.uint8)
        if edge_attr.size(-1) >= 2:
            ids = torch.arange(src.numel(), device=src.device)
            neighbor = ids.new_full(batch.shape, -1)
            neighbor.scatter_reduce_(0, src, torch.where(adjacent, ids, -1), "amax")
            ref = neighbor[src]
            dt, dy = edge_attr[:, :2].double().unbind(1)
            a = ref.clamp_min(0)
            cross = dy * dt[a] - dy[a] * dt
            ok = (j > i + 1) & (ref >= 0)
            code = torch.where(ok & (cross > 0), 2, code)
            code = torch.where(ok & (cross < 0), 3, code)
        packed = code.new_zeros((valid.size(0), width, width))
        packed[batch[src], i, j] = code
        return pos, valid, packed | packed.transpose(1, 2)


def _topology(batch, offsets, width, edge_index, edge_attr):
    pos, valid, code = _codes(batch, offsets, width, edge_index, edge_attr)
    keys = valid | (torch.arange(width, device=batch.device)[None, :] == 0)
    return pos, width, valid, keys, (code == 1).float(), (code == 2).float(), (code == 3).float()


def _pack_beat_topology(
    batch: Tensor,
    num_subgraphs: int,
    edge_index: Tensor,
    edge_attr: Tensor,
) -> tuple[Tensor, int, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Return positions, width, valid rows, safe keys and three symmetric edge masks."""
    offsets, width = _layout(batch, num_subgraphs)
    return _topology(batch, offsets, width, edge_index, edge_attr)


def build_pairwise_beat_features(
    t_dense: Tensor,
    y_dense: Tensor,
    valid: Tensor,
    is_adj: Tensor,
    is_upper: Tensor,
    is_lower: Tensor,
) -> Tensor:
    """Continuous directed geometry and symmetric frozen visibility indicators."""
    t_f = t_dense.float()
    y_f = y_dense.float()
    dt = t_f[:, None, :] - t_f[:, :, None]
    dy = y_f[:, None, :] - y_f[:, :, None]
    rise_rate = torch.asinh(_ECG_BOX_SEC * dy / (dt.abs() + _SLOPE_DT_FLOOR_SEC))
    valid_f = (valid[:, :, None] & valid[:, None, :]).float()

    return torch.stack(
        [
            dt * valid_f,
            dy * valid_f,
            rise_rate * valid_f,
            is_adj,
            is_upper,
            is_lower,
        ],
        dim=-1,
    )


def _apply_continuous_rope(
    q: Tensor,
    k: Tensor,
    cos: Tensor,
    sin: Tensor,
) -> tuple[Tensor, Tensor]:
    """Rotate even/odd head channels of ``q`` and ``k`` ``[S, H, K, D]`` in float32."""
    q_f = q.float()
    k_f = k.float()
    q0, q1 = q_f[..., 0::2], q_f[..., 1::2]
    k0, k1 = k_f[..., 0::2], k_f[..., 1::2]
    q_rot = torch.stack([q0 * cos - q1 * sin, q0 * sin + q1 * cos], dim=-1).flatten(-2)
    k_rot = torch.stack([k0 * cos - k1 * sin, k0 * sin + k1 * cos], dim=-1).flatten(-2)
    return q_rot.to(q.dtype), k_rot.to(k.dtype)


class _BeatGpsAttention(nn.Module):
    """Pre-Norm QK-Norm multi-head self-attention with continuous-time RoPE and pairwise bias."""

    def __init__(
        self,
        hidden_channels: int,
        num_heads: int,
        attn_dropout: float,
        dropout: float,
        layerscale_init: float,
        ffn_mult: float,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_channels // num_heads
        self.attn_dropout_p = attn_dropout

        self.norm_attn = nn.LayerNorm(hidden_channels)
        self.qkv = nn.Linear(hidden_channels, 3 * hidden_channels)
        self.norm_q = nn.LayerNorm(self.head_dim)
        self.norm_k = nn.LayerNorm(self.head_dim)
        self.out = nn.Linear(hidden_channels, hidden_channels)
        self.gamma_attn = nn.Parameter(torch.full((hidden_channels,), layerscale_init))

        ffn_hidden = max(round(hidden_channels * ffn_mult), 16)
        self.norm_ffn = nn.LayerNorm(hidden_channels)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_channels, ffn_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_hidden, hidden_channels),
        )
        self.gamma_ffn = nn.Parameter(torch.full((hidden_channels,), layerscale_init))
        self.dropout = nn.Dropout(dropout)

    def compact(self, normalized, local, offsets, cos, sin, bias, export, next_norm):
        from models.beat_graph_gps_kernels import beat_attention, mix

        dtype = local.dtype
        params = torch.stack(
            [self.norm_q.weight, self.norm_q.bias, self.norm_k.weight, self.norm_k.bias]
        ).float()
        attn, weights, _, _ = beat_attention(
            normalized.to(dtype),
            self.qkv.weight.to(dtype),
            self.qkv.bias.to(dtype),
            offsets,
            cos,
            sin,
            bias,
            params,
            self.attn_dropout_p if self.training else 0.0,
            self.norm_q.eps,
            export,
        )
        drop = self.dropout.p if self.training else 0.0
        first, _, hidden_drop, second = self.ffn
        result, next_input, *_ = mix(
            local,
            attn,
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
            next_norm.weight if next_norm is not None else None,
            next_norm.bias if next_norm is not None else None,
            drop,
            hidden_drop.p if self.training else 0.0,
            self.norm_ffn.eps,
            next_norm.eps if next_norm is not None else 0.0,
        )
        return result, next_input, weights

    def forward_global(
        self,
        h_dense: Tensor,
        cos: Tensor,
        sin: Tensor,
        attn_bias: Tensor,
        valid: Tensor,
        *,
        return_attention: bool = False,
    ) -> tuple[Tensor, Tensor | None]:
        """Run global self-attention on ``h_dense [S, K, H]``."""
        s, k, h = h_dense.shape
        qkv = self.qkv(self.norm_attn(h_dense)).view(s, k, 3, self.num_heads, self.head_dim)
        q, k_t, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        q = self.norm_q(q)
        k_t = self.norm_k(k_t)
        q, k_t = _apply_continuous_rope(q, k_t, cos, sin)
        q = q.to(v.dtype)
        k_t = k_t.to(v.dtype)

        weights = None
        if return_attention:
            scores = (q.float() @ k_t.float().transpose(-2, -1)) / math.sqrt(self.head_dim)
            weights = (scores + attn_bias.float()).softmax(-1) * valid[:, None, :, None]
        if weights is not None and self.training:
            attn = nn_func.dropout(weights, self.attn_dropout_p).to(v.dtype) @ v
        else:
            attn = nn_func.scaled_dot_product_attention(
                q,
                k_t,
                v,
                attn_mask=attn_bias.to(v.dtype),
                dropout_p=self.attn_dropout_p if self.training else 0.0,
            )
        out = self.out(attn.transpose(1, 2).reshape(s, k, h))
        return self.dropout(self.gamma_attn.to(out.dtype) * out), weights

    def forward_ffn(self, h: Tensor) -> Tensor:
        """Apply Pre-Norm LayerScale FFN residual to ``h [N, H]``."""
        ff = self.ffn(self.norm_ffn(h))
        return h + self.dropout(self.gamma_ffn.to(ff.dtype) * ff)


class BeatGraphGPS(nn.Module):
    """Parallel local and global updates followed by a compact residual MLP."""

    rope_freqs: Tensor

    def __init__(
        self,
        in_channels: int = 3,
        hidden_channels: int = 128,
        mlp_hidden: int = 256,
        num_layers: int = 3,
        edge_dim: int = 2,
        num_heads: int = 4,
        dropout: float = 0.10,
        attn_dropout: float | None = None,
        layerscale_init: float = 0.1,
        ffn_mult: float = 2.0,
    ) -> None:
        super().__init__()
        if in_channels <= 0:
            raise ValueError(f"in_channels must be > 0, got {in_channels}")
        if hidden_channels <= 0:
            raise ValueError(f"hidden_channels must be > 0, got {hidden_channels}")
        if mlp_hidden <= 0:
            raise ValueError(f"mlp_hidden must be > 0, got {mlp_hidden}")
        if num_layers <= 0:
            raise ValueError(f"num_layers must be > 0, got {num_layers}")
        if num_heads <= 0:
            raise ValueError(f"num_heads must be > 0, got {num_heads}")
        if hidden_channels % num_heads != 0:
            raise ValueError(
                f"hidden_channels ({hidden_channels}) must be divisible by num_heads ({num_heads})"
            )
        head_dim = hidden_channels // num_heads
        if head_dim % 2 != 0:
            raise ValueError(
                f"beat_encoder head_dim ({head_dim}) must be even for Continuous-Time RoPE"
            )

        eff_attn_drop = dropout if attn_dropout is None else attn_dropout
        self.input_proj = nn.Linear(in_channels, hidden_channels)
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        self.gps_layers = nn.ModuleList()
        for _ in range(num_layers):
            mlp = nn.Sequential(
                nn.Linear(hidden_channels, mlp_hidden),
                nn.ReLU(),
                nn.Linear(mlp_hidden, hidden_channels),
            )
            self.convs.append(GINEConv(mlp, train_eps=True, edge_dim=edge_dim))
            self.norms.append(nn.LayerNorm(hidden_channels))
            self.gps_layers.append(
                _BeatGpsAttention(
                    hidden_channels=hidden_channels,
                    num_heads=num_heads,
                    attn_dropout=eff_attn_drop,
                    dropout=dropout,
                    layerscale_init=layerscale_init,
                    ffn_mult=ffn_mult,
                )
            )

        self.pair_bias_mlp = nn.Sequential(
            nn.Linear(PAIRWISE_BIAS_DIM, 16),
            nn.GELU(),
            nn.Linear(16, num_layers * num_heads),
        )
        half_d = head_dim // 2
        freqs = math.pi * torch.logspace(0.0, math.log10(200.0), half_d, dtype=torch.float32)
        self.register_buffer("rope_freqs", freqs, persistent=False)

        self.dropout = nn.Dropout(dropout)
        self.hidden_channels = hidden_channels
        self.mlp_hidden = mlp_hidden
        self.edge_dim = edge_dim
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.encoder = "graph_gps"
        self.cuda_kernels = kernels_support(hidden_channels, mlp_hidden, edge_dim)
        self._frozen_codes_edge_attr: Tensor | None = None
        self._frozen_codes_subgraphs: int = 0

    def node_embeddings(
        self,
        x: Tensor,
        edge_index: Tensor,
        edge_attr: Tensor,
        *,
        batch: Tensor,
        num_subgraphs: int,
        node_rpeak_t: Tensor,
        node_y: Tensor,
        return_attention: bool = False,
        max_beat_nodes: int | None = None,
    ) -> tuple[Tensor, list[Tensor] | None]:
        """Return ``(node_emb [N, H] float32, beat_attn_list | None)``."""
        n = x.size(0)
        if n == 0 or num_subgraphs == 0:
            return x.new_zeros((n, self.hidden_channels), dtype=torch.float32), (
                [] if return_attention else None
            )

        if max_beat_nodes is not None:
            offsets = _offsets(batch, num_subgraphs)
            max_k = max(int(max_beat_nodes), 1)
        else:
            offsets, max_k = _layout(batch, num_subgraphs)
        h = self.input_proj(x)
        if x.is_cuda and not self.cuda_kernels:
            raise ValueError(
                "the GINE kernels of BeatGraphGPS need power-of-two hidden_channels and "
                f"mlp_hidden of 16 or more and edge_dim 2, got {self.hidden_channels}, "
                f"{self.mlp_hidden} and {self.edge_dim}; run on CPU or change its sizes"
            )

        use_cuda_gine = self.cuda_kernels and x.is_cuda and not edge_attr.requires_grad
        graph = None
        if use_cuda_gine:
            from models import gine_block

            graph = gine_block.build_message_graph(edge_index, edge_attr, n)

        compact = (
            use_cuda_gine
            and (not return_attention or not self.training)
            and self.hidden_channels == 128
            and self.num_heads == 4
            and self.num_layers == 3
            and self.gps_layers[0].ffn[0].out_features == 256
            and max_k <= 32
            and torch.is_autocast_enabled("cuda")
            and h.dtype == torch.bfloat16
            and not node_rpeak_t.requires_grad
            and not node_y.requires_grad
            and not self.rope_freqs.requires_grad
        )
        codes_attr = edge_attr
        if self._frozen_codes_edge_attr is not None:
            if (
                self._frozen_codes_subgraphs is None
                or self._frozen_codes_subgraphs <= 0
                or num_subgraphs % self._frozen_codes_subgraphs != 0
            ):
                raise ValueError("frozen Dual-NVG codes subgraph count does not divide batch")
            copies = num_subgraphs // self._frozen_codes_subgraphs
            codes_attr = self._frozen_codes_edge_attr.repeat(copies, 1)
            if codes_attr.shape[0] != edge_index.shape[1]:
                raise ValueError("frozen Dual-NVG codes edge count disagrees with edge_index")

        if compact:
            from models.beat_graph_gps_kernels import pair_bias

            _, _, code = _codes(batch, offsets, max_k, edge_index, codes_attr)
            first, _, second = self.pair_bias_mlp
            layer_biases = pair_bias(
                node_rpeak_t.float().contiguous(),
                node_y.float().contiguous(),
                offsets,
                code.contiguous(),
                first.weight,
                first.bias,
                second.weight,
                second.bias,
            )
            normalized = self.gps_layers[0].norm_attn(h)
            angles = node_rpeak_t.float()[:, None] * self.rope_freqs
        else:
            pos, _, valid, keys, adj, upper, lower = _topology(
                batch, offsets, max_k, edge_index, codes_attr
            )
            t = node_rpeak_t.new_zeros(valid.shape, dtype=torch.float32)
            y = node_y.new_zeros(valid.shape, dtype=torch.float32)
            t[batch, pos] = node_rpeak_t.float()
            y[batch, pos] = node_y.float()
            features = build_pairwise_beat_features(t, y, valid, adj, upper, lower)
            raw = self.pair_bias_mlp(features)
            biases = raw.view(num_subgraphs, max_k, max_k, self.num_layers, self.num_heads)
            biases = biases.permute(3, 0, 4, 1, 2)
            layer_biases = biases.unbind(0)
            angles = t[:, None, :, None] * self.rope_freqs
        cos, sin = angles.cos().contiguous(), angles.sin().contiguous()

        drop_p = self.dropout.p if self.training else 0.0
        attn_maps: list[Tensor] | None = [] if return_attention else None

        for layer_idx, (conv, norm, gps) in enumerate(
            zip(self.convs, self.norms, self.gps_layers, strict=True)
        ):
            if use_cuda_gine:
                from models import gine_block

                assert graph is not None
                h_local = gine_block.gine_block(
                    h, graph, conv.lin, conv.eps, conv.nn[0], conv.nn[2], norm, drop_p
                )
            else:
                h_local = norm(h + self.dropout(conv(h, edge_index, edge_attr=edge_attr)))

            bias = layer_biases[layer_idx]
            if compact:
                next_norm = (
                    self.gps_layers[layer_idx + 1].norm_attn
                    if layer_idx + 1 < self.num_layers
                    else None
                )
                h, normalized, weights = gps.compact(
                    normalized, h_local, offsets, cos, sin, bias, return_attention, next_norm
                )
            else:
                dense = h.new_zeros((num_subgraphs, max_k, self.hidden_channels))
                dense[batch, pos] = h
                delta, weights = gps.forward_global(
                    dense,
                    cos,
                    sin,
                    bias.masked_fill(~keys[:, None, None, :], -torch.inf),
                    valid,
                    return_attention=return_attention,
                )
                h_mid = h_local + delta[batch, pos].to(h_local.dtype)
                h = gps.forward_ffn(h_mid)
            if attn_maps is not None and weights is not None:
                attn_maps.append(weights)

        return h.float(), attn_maps

    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        edge_attr: Tensor,
        batch: Tensor,
        num_subgraphs: int,
        *,
        node_rpeak_t: Tensor,
        node_y: Tensor,
        return_attention: bool = False,
        max_beat_nodes: int | None = None,
    ) -> tuple[Tensor, list[Tensor] | None]:
        h, attn_maps = self.node_embeddings(
            x,
            edge_index,
            edge_attr,
            batch=batch,
            num_subgraphs=num_subgraphs,
            node_rpeak_t=node_rpeak_t,
            node_y=node_y,
            return_attention=return_attention,
            max_beat_nodes=max_beat_nodes,
        )
        return global_mean_pool(h, batch, size=num_subgraphs), attn_maps
