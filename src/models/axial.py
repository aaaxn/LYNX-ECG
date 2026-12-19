"""Phase 1 regional readout, Phase 2/3 beat-lead transformer, and class-query pooling."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
from torch import Tensor
from torch.nn import functional as nn_func
from torch_geometric.utils import scatter
from torch_geometric.utils import softmax as group_softmax

REGION_WINDOWS_S = ((-0.55, -0.22), (-0.22, -0.06), (-0.06, 0.12), (0.12, 0.45))
GLOBAL_RHYTHM_FEATURE_DIM = 8


def gate_mlp(hidden_channels: int) -> nn.Sequential:
    width = max(hidden_channels // 2, 8)
    return nn.Sequential(nn.Linear(hidden_channels, width), nn.ReLU(), nn.Linear(width, 1))


def lead_sequence_layout(group: Tensor) -> Tensor:
    """Return each beat's offset from the first beat of its group (``group`` must be contiguous)."""
    if group.numel() == 0:
        return group.new_empty(0, dtype=torch.long)
    index = torch.arange(group.size(0), device=group.device)
    is_start = torch.ones_like(group, dtype=torch.bool)
    is_start[1:] = group[1:] != group[:-1]
    start = torch.cummax(torch.where(is_start, index, 0), dim=0).values
    return index - start


class RegionalReadout(nn.Module):
    """Beat embedding from node embeddings and node times relative to the R peak."""

    def __init__(
        self,
        hidden_channels: int,
        windows: tuple[tuple[float, float], ...] = REGION_WINDOWS_S,
    ) -> None:
        super().__init__()
        self.windows = windows
        self.gate = gate_mlp(hidden_channels)
        self.proj = nn.Linear((len(windows) + 2) * hidden_channels, hidden_channels)

    def forward(
        self,
        h: Tensor,
        rpeak_t: Tensor,
        batch: Tensor,
        num_subgraphs: int,
        *,
        return_gate: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor]:
        """Return the beat embedding ``[S, H]``, plus the node gate ``[N]`` if ``return_gate``.

        ``proj`` reads six ``[H]`` slices in order: the four ``windows`` means, the gated
        sum, and the max (see ``explain.pathways.READOUT_BRANCHES``).
        """
        pools = []
        for lo, hi in self.windows:
            inside = ((rpeak_t >= lo) & (rpeak_t < hi)).to(h.dtype).unsqueeze(-1)
            total = scatter(h * inside, batch, dim=0, dim_size=num_subgraphs, reduce="sum")
            count = scatter(inside, batch, dim=0, dim_size=num_subgraphs, reduce="sum")
            pools.append(total / count.clamp(min=1.0))
        gate = group_softmax(self.gate(h), batch, num_nodes=num_subgraphs)
        pools.append(scatter(gate * h, batch, dim=0, dim_size=num_subgraphs, reduce="sum"))
        pools.append(scatter(h, batch, dim=0, dim_size=num_subgraphs, reduce="max"))
        emb = self.proj(torch.cat(pools, dim=-1))
        if return_gate:
            return emb, gate.squeeze(-1)
        return emb


class PreNormLayer(nn.Module):
    """Pre-Norm transformer layer whose attention takes an additive mask."""

    def __init__(self, hidden_channels: int, num_heads: int, dropout: float) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.dropout_p = dropout
        self.norm_attn = nn.LayerNorm(hidden_channels)
        self.qkv = nn.Linear(hidden_channels, 3 * hidden_channels)
        self.norm_q = nn.LayerNorm(hidden_channels // num_heads)
        self.norm_k = nn.LayerNorm(hidden_channels // num_heads)
        self.out = nn.Linear(hidden_channels, hidden_channels)
        self.norm_ff = nn.LayerNorm(hidden_channels)
        self.ff = nn.Sequential(
            nn.Linear(hidden_channels, 2 * hidden_channels),
            nn.GELU(),
            nn.Linear(2 * hidden_channels, hidden_channels),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(
        self, x: Tensor, mask: Tensor, *, return_attention: bool = False
    ) -> Tensor | tuple[Tensor, Tensor]:
        """``x`` ``[G, T, H]``; ``mask`` additive, broadcastable to ``[G, heads, T, T]``.

        With ``return_attention`` the attention is computed explicitly (float32 softmax) and
        its weights ``[G, heads, T, T]`` are returned next to the output.
        """
        g, t, h = x.shape
        qkv = self.qkv(self.norm_attn(x)).view(g, t, 3, self.num_heads, h // self.num_heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        q, k = self.norm_q(q), self.norm_k(k)
        dropout_p = self.dropout_p if self.training else 0.0
        weights: Tensor | None = None
        if return_attention:
            scores = (q @ k.transpose(-2, -1)) / math.sqrt(q.size(-1)) + mask.to(q.dtype)
            weights = torch.softmax(scores.float(), dim=-1)
            attn = nn_func.dropout(weights, dropout_p, self.training).to(v.dtype) @ v
        else:
            attn = nn_func.scaled_dot_product_attention(
                q, k, v, attn_mask=mask.to(q.dtype), dropout_p=dropout_p
            )
        x = x + self.dropout(self.out(attn.transpose(1, 2).reshape(g, t, h)))
        x = x + self.dropout(self.ff(self.norm_ff(x)))
        if weights is not None:
            return x, weights
        return x


def compute_global_rhythm_features(
    times: Tensor,
    valid: Tensor,
    lead_present: Tensor,
    batch_size: int,
    num_leads: int,
) -> Tensor:
    """Compute 8 exam-level rhythm summary features from dense ``[B*L, T]`` beat times."""
    with torch.no_grad():
        max_len = times.size(1)
        t_blt = times.view(batch_size, num_leads, max_len).float()
        v_blt = valid.view(batch_size, num_leads, max_len)
        zeros = t_blt.new_zeros((batch_size,))

        beats_per_lead = v_blt.sum(dim=2).float()
        lead_cnt = lead_present.sum(dim=1).float().clamp(min=1.0)
        mean_beats = (beats_per_lead * lead_present.float()).sum(dim=1) / lead_cnt
        log_n_beats = torch.log1p(mean_beats)

        t_flat = t_blt.reshape(batch_size, -1)
        v_flat = v_blt.reshape(batch_size, -1)
        has_any = v_flat.any(dim=1)
        t_max = torch.where(v_flat, t_flat, -1e9).max(dim=1).values
        t_min = torch.where(v_flat, t_flat, 1e9).min(dim=1).values
        exam_span = torch.where(has_any, (t_max - t_min).clamp(min=0.0) / 10.0, zeros)

        if max_len >= 2:
            rr = (t_blt[:, :, 1:] - t_blt[:, :, :-1]).clamp(min=0.15, max=3.0)
            rr_valid = v_blt[:, :, 1:] & v_blt[:, :, :-1]
            rr_flat = rr.reshape(batch_size, -1)
            rv_flat = rr_valid.reshape(batch_size, -1)
            m = rr_flat.size(1)
            rr_cnt = rv_flat.sum(dim=1)
            has_rr = rr_cnt > 0
            rr_cnt_f = rr_cnt.float().clamp(min=1.0)

            rr_sum = torch.where(rv_flat, rr_flat, zeros[:, None]).sum(dim=1)
            mean_rr = (rr_sum / rr_cnt_f).clamp(min=0.15, max=3.0)
            diff_sq = torch.where(rv_flat, (rr_flat - mean_rr[:, None]) ** 2, zeros[:, None])
            rr_std = torch.sqrt((diff_sq.sum(dim=1) / rr_cnt_f).clamp(min=0.0))
            rr_cv = torch.where(has_rr, rr_std / mean_rr, zeros)

            rr_sorted = torch.where(rv_flat, rr_flat, 1e9).sort(dim=1).values
            max_idx = (rr_cnt - 1).clamp(min=0, max=m - 1)
            idx_med = (rr_cnt // 2).clamp(min=0, max=m - 1).minimum(max_idx)
            idx_p10 = (rr_cnt // 10).clamp(min=0, max=m - 1).minimum(max_idx)
            idx_p90 = ((rr_cnt * 9) // 10).clamp(min=0, max=m - 1).minimum(max_idx)
            med_rr = rr_sorted.gather(1, idx_med[:, None]).squeeze(1).clamp(min=0.15, max=3.0)
            p10_rr = rr_sorted.gather(1, idx_p10[:, None]).squeeze(1).clamp(min=0.15, max=3.0)
            p90_rr = rr_sorted.gather(1, idx_p90[:, None]).squeeze(1).clamp(min=0.15, max=3.0)

            log_med_rr = torch.where(has_rr, torch.log(med_rr), zeros)
            med_hr = torch.where(has_rr, (60.0 / med_rr) / 100.0, zeros)
            p10_hr = torch.where(has_rr, (60.0 / p90_rr) / 100.0, zeros)
            p90_hr = torch.where(has_rr, (60.0 / p10_rr) / 100.0, zeros)

            if max_len >= 3:
                drr = (rr[:, :, 1:] - rr[:, :, :-1]).reshape(batch_size, -1)
                dv = (rr_valid[:, :, 1:] & rr_valid[:, :, :-1]).reshape(batch_size, -1)
                d_cnt = dv.sum(dim=1)
                d_sq = torch.where(dv, drr * drr, zeros[:, None]).sum(dim=1)
                rmssd = torch.where(
                    d_cnt > 0,
                    torch.sqrt((d_sq / d_cnt.float().clamp(min=1.0)).clamp(min=0.0)),
                    zeros,
                )
            else:
                rmssd = zeros
        else:
            log_med_rr = med_hr = p10_hr = p90_hr = rr_cv = rmssd = zeros

        return torch.stack(
            [log_med_rr, med_hr, p10_hr, p90_hr, rr_cv, rmssd, log_n_beats, exam_span],
            dim=-1,
        )


class BeatLeadTransformer(nn.Module):
    """Beats of each lead, then leads of each exam."""

    def __init__(
        self,
        hidden_channels: int,
        num_leads: int,
        num_beat_features: int,
        num_heads: int,
        beat_layers: int,
        lead_layers: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.hidden_channels = hidden_channels
        self.num_leads = num_leads
        self.beat_lead_embedding = nn.Embedding(num_leads, hidden_channels)
        self.beat_feature_proj = nn.Linear(num_beat_features, hidden_channels)
        self.time_bias = nn.Sequential(nn.Linear(1, 16), nn.GELU(), nn.Linear(16, num_heads))
        self.beat_layers = nn.ModuleList(
            PreNormLayer(hidden_channels, num_heads, dropout) for _ in range(beat_layers)
        )
        self.beat_norm = nn.LayerNorm(hidden_channels)
        self.beat_gate = gate_mlp(hidden_channels)
        self.lead_embedding = nn.Embedding(num_leads, hidden_channels)
        self.global_rhythm_proj = nn.Sequential(
            nn.Linear(GLOBAL_RHYTHM_FEATURE_DIM, hidden_channels),
            nn.GELU(),
            nn.Linear(hidden_channels, hidden_channels),
        )
        self.global_rhythm_scale = nn.Parameter(torch.full((hidden_channels,), 0.1))
        self.lead_layers = nn.ModuleList(
            PreNormLayer(hidden_channels, num_heads, dropout) for _ in range(lead_layers)
        )
        self.lead_norm = nn.LayerNorm(hidden_channels)

    def forward(
        self,
        beat_emb: Tensor,
        beat_feat: Tensor,
        beat_rpeak_t: Tensor,
        subgraph_lead: Tensor,
        subgraph_exam: Tensor,
        batch_size: int,
        max_len: int | None = None,
        *,
        return_lead_attention: bool = False,
    ) -> tuple[Tensor, Tensor, Tensor] | tuple[Tensor, Tensor, Tensor, list[Tensor]]:
        """Return ``(lead_emb [B, L, H], lead_present [B, L], beat_gate [S])``.

        With ``return_lead_attention`` a fourth item lists each lead layer's self-attention
        ``[B, heads, L, L]``.
        """
        num_groups = batch_size * self.num_leads
        group = subgraph_exam * self.num_leads + subgraph_lead
        position = lead_sequence_layout(group)
        if max_len is None:
            max_len = int(position.max() + 1) if position.numel() else 1

        tokens = (
            beat_emb
            + self.beat_lead_embedding(subgraph_lead)
            + self.beat_feature_proj(beat_feat.to(beat_emb.dtype))
        )
        dense = tokens.new_zeros((num_groups, max_len, self.hidden_channels))
        dense[group, position] = tokens
        times = beat_rpeak_t.new_zeros((num_groups, max_len))
        times[group, position] = beat_rpeak_t
        valid = torch.zeros((num_groups, max_len), dtype=torch.bool, device=tokens.device)
        valid[group, position] = True
        lead_present = valid[:, 0].view(batch_size, self.num_leads)
        keys = valid.clone()
        keys[:, 0] = True

        delta = (times.unsqueeze(1) - times.unsqueeze(2)).unsqueeze(-1)
        bias = self.time_bias(delta).permute(0, 3, 1, 2)
        bias = bias.masked_fill(~keys[:, None, None, :], float("-inf"))
        for layer in self.beat_layers:
            dense = layer(dense, bias)
        beats = self.beat_norm(dense[group, position])

        gate = group_softmax(self.beat_gate(beats), group, num_nodes=num_groups)
        lead_emb = scatter(gate * beats, group, dim=0, dim_size=num_groups, reduce="sum")
        lead_emb = lead_emb.view(batch_size, self.num_leads, self.hidden_channels)
        lead_emb = lead_emb + self.lead_embedding.weight
        rhythm_feat = compute_global_rhythm_features(
            times, valid, lead_present, batch_size, self.num_leads
        ).to(lead_emb.dtype)
        rhythm_ctx = self.global_rhythm_proj(rhythm_feat) * self.global_rhythm_scale.to(
            lead_emb.dtype
        )
        lead_emb = lead_emb + rhythm_ctx.unsqueeze(1) * lead_present.unsqueeze(-1).to(
            lead_emb.dtype
        )
        any_present = lead_present.any(dim=1)
        readable = lead_present | ~any_present.unsqueeze(1)
        lead_mask = torch.zeros(
            (batch_size, 1, 1, self.num_leads), dtype=lead_emb.dtype, device=lead_emb.device
        ).masked_fill(~readable[:, None, None, :], float("-inf"))
        if not return_lead_attention:
            for layer in self.lead_layers:
                lead_emb = layer(lead_emb, lead_mask)
            return self.lead_norm(lead_emb), lead_present, gate.squeeze(-1)
        lead_attn: list[Tensor] = []
        for layer in self.lead_layers:
            lead_emb, weights = layer(lead_emb, lead_mask, return_attention=True)
            lead_attn.append(weights * any_present[:, None, None, None].to(weights.dtype))
        return self.lead_norm(lead_emb), lead_present, gate.squeeze(-1), lead_attn


class ClassQueryPool(nn.Module):
    """One learned query per class attends over the present leads."""

    def __init__(
        self,
        hidden_channels: int,
        num_classes: int,
        num_heads: int,
        hidden_multiplier: float,
        dropout: float,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.queries = nn.Parameter(torch.randn(num_classes, hidden_channels) * 0.02)
        self.q = nn.Linear(hidden_channels, hidden_channels)
        self.kv = nn.Linear(hidden_channels, 2 * hidden_channels)
        self.norm_q = nn.LayerNorm(hidden_channels // num_heads)
        self.norm_k = nn.LayerNorm(hidden_channels // num_heads)
        self.out = nn.Linear(hidden_channels, hidden_channels)
        width = max(int(hidden_channels * hidden_multiplier), 8)
        self.mlp = nn.Sequential(
            nn.LayerNorm(hidden_channels),
            nn.Linear(hidden_channels, width),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.class_weight = nn.Parameter(torch.randn(num_classes, width) / math.sqrt(width))
        self.class_bias = nn.Parameter(torch.zeros(num_classes))

    def forward(self, lead_emb: Tensor, lead_present: Tensor) -> tuple[Tensor, Tensor]:
        b, num_leads, h = lead_emb.shape
        d = h // self.num_heads
        q = self.norm_q(self.q(self.queries).view(-1, self.num_heads, d).transpose(0, 1))
        k, v = self.kv(lead_emb).view(b, num_leads, 2, self.num_heads, d).permute(2, 0, 3, 1, 4)
        k = self.norm_k(k)
        scores = torch.einsum("hcd,bhld->bhcl", q, k) / math.sqrt(d)
        any_present = lead_present.any(dim=1)
        readable = lead_present | ~any_present.unsqueeze(1)
        scores = scores.masked_fill(~readable[:, None, None, :], float("-inf"))
        weights = torch.softmax(scores.float(), dim=-1) * any_present[:, None, None, None].float()
        pooled = torch.einsum("bhcl,bhld->bchd", weights.to(v.dtype), v).reshape(b, -1, h)
        hidden = self.mlp(self.out(pooled))
        logits = (hidden * self.class_weight).sum(dim=-1) + self.class_bias
        return logits, weights.mean(dim=1)
