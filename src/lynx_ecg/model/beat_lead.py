"""From node embeddings to diagnoses: beats, then leads, then one query per class."""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F  # noqa: N812
from torch_geometric.utils import scatter
from torch_geometric.utils import softmax as group_softmax

from lynx_ecg.config.training import RhythmSource

# Seconds from the R peak: P wave, PR segment, QRS complex, T wave.
REGION_WINDOWS_S = ((-0.55, -0.22), (-0.22, -0.06), (-0.06, 0.12), (0.12, 0.45))
NUM_RHYTHM_FEATURES = 8


def _gate_mlp(channels: int) -> nn.Sequential:
    width = max(channels // 2, 8)
    return nn.Sequential(nn.Linear(channels, width), nn.ReLU(), nn.Linear(width, 1))


def _mask_bias(readable: Tensor, dtype: torch.dtype) -> Tensor:
    """Additive attention mask that hides the keys that are not ``readable``."""
    return torch.zeros_like(readable, dtype=dtype).masked_fill(~readable, float("-inf"))


class RegionalReadout(nn.Module):
    """One vector per beat: the mean of each region, a gated sum and the maximum."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.gate = _gate_mlp(channels)
        self.proj = nn.Linear((len(REGION_WINDOWS_S) + 2) * channels, channels)

    def forward(
        self, h: Tensor, node_rpeak_t: Tensor, batch: Tensor, num_graphs: int
    ) -> tuple[Tensor, Tensor]:
        """Return the beats ``[S, H]`` and the gate of each node ``[N]``."""

        def total(values: Tensor) -> Tensor:
            return scatter(values, batch, dim=0, dim_size=num_graphs, reduce="sum")

        pools = []
        for start, end in REGION_WINDOWS_S:
            inside = ((node_rpeak_t >= start) & (node_rpeak_t < end)).to(h.dtype).unsqueeze(-1)
            pools.append(total(h * inside) / total(inside).clamp(min=1.0))
        gate = group_softmax(self.gate(h), batch, num_nodes=num_graphs)
        largest = h.new_zeros(num_graphs, h.shape[1]).scatter_reduce_(
            0, batch[:, None].expand_as(h), h, "amax", include_self=False
        )
        pools += [total(gate * h), largest]
        return self.proj(torch.cat(pools, dim=-1)), gate.squeeze(-1)


class TransformerLayer(nn.Module):
    """Pre-norm attention with normalized queries and keys, then a residual MLP."""

    def __init__(self, channels: int, num_heads: int, dropout: float) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.norm_attn = nn.LayerNorm(channels)
        self.qkv = nn.Linear(channels, 3 * channels)
        self.norm_q = nn.LayerNorm(channels // num_heads)
        self.norm_k = nn.LayerNorm(channels // num_heads)
        self.out = nn.Linear(channels, channels)
        self.norm_ff = nn.LayerNorm(channels)
        self.ff = nn.Sequential(
            nn.Linear(channels, 2 * channels), nn.GELU(), nn.Linear(2 * channels, channels)
        )
        self.dropout = nn.Dropout(dropout)

    def forward(
        self, x: Tensor, mask: Tensor, *, return_attention: bool = False
    ) -> tuple[Tensor, Tensor | None]:
        """Attend within each row of ``x`` ``[G, T, H]``. The attention is ``[G, heads, T, T]``."""
        g, t, h = x.shape
        qkv = self.qkv(self.norm_attn(x)).view(g, t, 3, self.num_heads, h // self.num_heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        q, k = self.norm_q(q), self.norm_k(k)
        mask, weights = mask.to(q.dtype), None
        if return_attention:
            scores = q @ k.transpose(-2, -1) / math.sqrt(q.size(-1)) + mask
            weights = scores.float().softmax(dim=-1)
        dropout = self.dropout.p if self.training else 0.0
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=dropout)
        x = x + self.dropout(self.out(out.transpose(1, 2).reshape(g, t, h)))
        return x + self.dropout(self.ff(self.norm_ff(x))), weights


class IntervalEncoder(nn.Module):
    """Learned rhythm vector of an exam, from the intervals between the beats of each lead."""

    def __init__(self, channels: int, width: int = 64) -> None:
        super().__init__()
        self.in_mlp = nn.Sequential(
            nn.Linear(2, width), nn.GELU(), nn.Linear(width, width), nn.GELU()
        )
        self.conv = nn.Conv1d(width, width, kernel_size=3, padding=1)
        self.out_proj = nn.Sequential(
            nn.Linear(width * 3 + 1, channels), nn.GELU(), nn.Linear(channels, channels)
        )
        self.scale = nn.Parameter(torch.full((channels,), 0.1))

    def forward(self, times: Tensor, valid: Tensor) -> Tensor:
        """``times`` and ``valid`` are ``[B, L, T]``, with at least two beat slots."""
        rr = times.diff(dim=2).clamp(min=0.05, max=5.0).flatten(0, 1)
        used = (valid[:, :, 1:] & valid[:, :, :-1]).flatten(0, 1).unsqueeze(-1)
        h = self.in_mlp(torch.stack([rr, rr.log()], dim=-1).to(self.scale.dtype)) * used
        h = h + F.gelu(self.conv(h.transpose(1, 2)).transpose(1, 2)) * used
        h, used = h.reshape(len(times), -1, h.size(-1)), used.reshape(len(times), -1, 1)

        total = used.sum(dim=1)
        count, any_interval = total.float().clamp(min=1.0), (total > 0).to(h.dtype)
        mean = (h * used).sum(dim=1) / count.to(h.dtype)
        variance = (((h - mean.unsqueeze(1)) * used).float() ** 2).sum(dim=1) / count
        std = variance.clamp(min=1e-6).sqrt().to(h.dtype) * any_interval
        largest = h.masked_fill(~used, -1e4).max(dim=1).values * any_interval
        leads = valid[:, :, 0].sum(dim=1, keepdim=True).float().clamp(min=1.0)
        per_lead = torch.log1p(total.float() / leads).to(h.dtype)
        return self.out_proj(torch.cat([mean, std, largest, per_lead], dim=-1)) * self.scale


@torch.no_grad()
def rhythm_features(times: Tensor, valid: Tensor) -> Tensor:
    """Rate and irregularity of an exam, ``[B, 8]``, from beat times ``[B, L, T]`` with T >= 3."""
    rr = times.diff(dim=2).clamp(min=0.15, max=3.0)
    used = valid[:, :, 1:] & valid[:, :, :-1]
    flat, mask = rr.flatten(1), used.flatten(1)
    total = mask.sum(dim=1)
    count = total.clamp(min=1).float()
    mean = ((flat * mask).sum(dim=1) / count).clamp(min=0.15, max=3.0)
    std = (((flat - mean[:, None]) ** 2 * mask).sum(dim=1) / count).sqrt()
    ranked = flat.masked_fill(~mask, 1e9).sort(dim=1).values
    low, median, high = (
        ranked.gather(1, (total * tenths // 10)[:, None]).squeeze(1).clamp(min=0.15, max=3.0)
        for tenths in (1, 5, 9)
    )
    rate = [60.0 / interval / 100.0 for interval in (median, high, low)]
    change, both = rr.diff(dim=2), used[:, :, 1:] & used[:, :, :-1]
    rmssd = ((change**2 * both).sum(dim=(1, 2)) / both.sum(dim=(1, 2)).clamp(min=1)).sqrt()
    intervals = torch.stack([median.log(), *rate, std / mean, rmssd], dim=-1)

    leads = valid[:, :, 0].sum(dim=1).float().clamp(min=1.0)
    beats = torch.log1p(valid.sum(dim=(1, 2)).float() / leads)
    first = times.masked_fill(~valid, 1e9).amin(dim=(1, 2))
    last = times.masked_fill(~valid, -1e9).amax(dim=(1, 2))
    span = (last - first).clamp(min=0.0) / 10.0
    return torch.cat([intervals * (total > 0)[:, None], beats[:, None], span[:, None]], dim=-1)


class BeatLeadTransformer(nn.Module):
    """Attention between the beats of each lead, then between the leads of each exam."""

    def __init__(
        self,
        channels: int,
        num_leads: int,
        num_beat_features: int,
        num_heads: int,
        beat_layers: int,
        lead_layers: int,
        dropout: float,
        rhythm: RhythmSource,
    ) -> None:
        super().__init__()
        self.num_leads = num_leads
        self.rhythm = rhythm
        self.beat_lead_embedding = nn.Embedding(num_leads, channels)
        if rhythm == "handcrafted":
            self.beat_feature_proj = nn.Linear(num_beat_features, channels)
        self.time_bias = nn.Sequential(nn.Linear(1, 16), nn.GELU(), nn.Linear(16, num_heads))
        self.beat_layers = nn.ModuleList(
            TransformerLayer(channels, num_heads, dropout) for _ in range(beat_layers)
        )
        self.beat_norm = nn.LayerNorm(channels)
        self.beat_gate = _gate_mlp(channels)
        self.lead_embedding = nn.Embedding(num_leads, channels)
        if rhythm == "handcrafted":
            self.global_rhythm_proj = nn.Sequential(
                nn.Linear(NUM_RHYTHM_FEATURES, channels), nn.GELU(), nn.Linear(channels, channels)
            )
            self.global_rhythm_scale = nn.Parameter(torch.full((channels,), 0.1))
        else:
            self.interval_encoder = IntervalEncoder(channels)
        self.lead_layers = nn.ModuleList(
            TransformerLayer(channels, num_heads, dropout) for _ in range(lead_layers)
        )
        self.lead_norm = nn.LayerNorm(channels)

    def _rhythm_vector(self, times: Tensor, valid: Tensor) -> Tensor:
        missing = max(3 - times.size(1), 0)
        shape = (-1, self.num_leads, times.size(1) + missing)
        times, valid = (F.pad(values, (0, missing)).view(shape) for values in (times, valid))
        if self.rhythm == "learned":
            return self.interval_encoder(times.float(), valid)
        features = rhythm_features(times.float(), valid)
        out = self.global_rhythm_proj(features)
        return out * self.global_rhythm_scale.to(out.dtype)

    def forward(
        self,
        beats: Tensor,
        beat_feat: Tensor,
        beat_rpeak_t: Tensor,
        lead: Tensor,
        exam: Tensor,
        batch_size: int,
        max_lead_beats: int | None = None,
        *,
        return_attention: bool = False,
    ) -> tuple[Tensor, Tensor, Tensor, list[Tensor]]:
        """Return the leads ``[B, L, H]``, which leads are present ``[B, L]``, the gate of each
        beat ``[S]`` and, if asked, the attention ``[B, heads, L, L]`` of each lead layer.

        The beats of a lead must be together and in time order.
        """
        rows = batch_size * self.num_leads
        row = exam * self.num_leads + lead
        counts = torch.zeros(rows, dtype=torch.long, device=row.device)
        counts.scatter_add_(0, row, torch.ones_like(row))
        index = torch.arange(row.numel(), device=row.device)
        first = torch.zeros_like(counts).scatter_reduce_(0, row, index, "amin", include_self=False)
        slot = index - first[row]
        width = max_lead_beats or int(counts.max())

        tokens = beats + self.beat_lead_embedding(lead)
        if self.rhythm == "handcrafted":
            tokens = tokens + self.beat_feature_proj(beat_feat.to(beats.dtype))
        dense = tokens.new_zeros((rows, width, tokens.size(-1)))
        dense[row, slot] = tokens
        times = beat_rpeak_t.new_zeros((rows, width))
        times[row, slot] = beat_rpeak_t
        valid = torch.arange(width, device=row.device) < counts[:, None]
        present = (counts > 0).view(batch_size, self.num_leads)

        gaps = (times.unsqueeze(1) - times.unsqueeze(2)).unsqueeze(-1)
        bias = self.time_bias(gaps).permute(0, 3, 1, 2)
        # An absent lead keeps its first slot, because attention over no key is NaN.
        readable = valid | (torch.arange(width, device=row.device) == 0)
        bias = bias.masked_fill(~readable[:, None, None, :], float("-inf"))
        for layer in self.beat_layers:
            dense, _ = layer(dense, bias)
        beats = self.beat_norm(dense[row, slot])
        gate = group_softmax(self.beat_gate(beats), row, num_nodes=rows)
        leads = scatter(gate * beats, row, dim=0, dim_size=rows, reduce="sum")

        leads = leads.view(batch_size, self.num_leads, -1) + self.lead_embedding.weight
        rhythm = self._rhythm_vector(times, valid).to(leads.dtype)
        leads = leads + rhythm.unsqueeze(1) * present.unsqueeze(-1).to(leads.dtype)
        # An exam without leads reads all of them, for the same reason.
        readable = present | ~present.any(dim=1, keepdim=True)
        mask = _mask_bias(readable[:, None, None, :], leads.dtype)
        maps = []
        for layer in self.lead_layers:
            leads, weights = layer(leads, mask, return_attention=return_attention)
            if weights is not None:
                maps.append(weights)
        return self.lead_norm(leads), present, gate.squeeze(-1), maps


class ClassQueryPool(nn.Module):
    """One learned query per class reads the present leads."""

    def __init__(
        self,
        channels: int,
        num_classes: int,
        num_heads: int,
        hidden_multiplier: float,
        dropout: float,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.queries = nn.Parameter(torch.randn(num_classes, channels) * 0.02)
        self.q = nn.Linear(channels, channels)
        self.kv = nn.Linear(channels, 2 * channels)
        self.norm_q = nn.LayerNorm(channels // num_heads)
        self.norm_k = nn.LayerNorm(channels // num_heads)
        self.out = nn.Linear(channels, channels)
        width = max(int(channels * hidden_multiplier), 8)
        self.mlp = nn.Sequential(
            nn.LayerNorm(channels), nn.Linear(channels, width), nn.ReLU(), nn.Dropout(dropout)
        )
        self.class_weight = nn.Parameter(torch.randn(num_classes, width) / math.sqrt(width))
        self.class_bias = nn.Parameter(torch.zeros(num_classes))

    def forward(self, leads: Tensor, present: Tensor) -> tuple[Tensor, Tensor]:
        """Return the logits ``[B, C]`` and the attention of each class ``[B, C, L]``.

        An exam without leads gets zero attention, which the lead Shapley values need.
        """
        b, num_leads, h = leads.shape
        d = h // self.num_heads
        q = self.norm_q(self.q(self.queries).view(-1, self.num_heads, d).transpose(0, 1))
        k, v = self.kv(leads).view(b, num_leads, 2, self.num_heads, d).permute(2, 0, 3, 1, 4)
        scores = torch.einsum("hcd,bhld->bhcl", q, self.norm_k(k)) / math.sqrt(d)
        any_present = present.any(dim=1)
        readable = present | ~any_present.unsqueeze(1)
        scores = scores.masked_fill(~readable[:, None, None, :], float("-inf"))
        weights = scores.float().softmax(dim=-1) * any_present[:, None, None, None]
        pooled = torch.einsum("bhcl,bhld->bchd", weights.to(v.dtype), v).reshape(b, -1, h)
        logits = (self.mlp(self.out(pooled)) * self.class_weight).sum(dim=-1) + self.class_bias
        return logits, weights.mean(dim=1)
