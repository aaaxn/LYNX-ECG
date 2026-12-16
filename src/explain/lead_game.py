"""Exact 12-lead Shapley values, lead interactions, and native LYNX v3 attention extraction."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor

from explain._inputs import validate_input_keys
from explain.occlusion import delete_subgraphs
from models.hier_model import LynxECGModel


@dataclass(frozen=True)
class AttentionSummary:
    """Native LYNX v3 attention maps from one forward pass over a single exam."""

    logits: Tensor
    inter_lead_per_class: Tensor
    lead_present: Tensor
    intra_lead_gate: Tensor
    intra_beat_node_attention: Tensor


@torch.no_grad()
def extract_attention_summary(model: LynxECGModel, inputs: dict[str, Any]) -> AttentionSummary:
    """Return ClassQueryPool lead weights, beat gates, and BeatGraphGPS node attention ``[N]``."""
    validate_input_keys(inputs)
    if int(inputs["batch_size"]) != 1:
        raise ValueError("extract_attention_summary expects batch_size == 1")
    was_training = model.training
    model.eval()
    try:
        out = model(**inputs, return_attention=True)
    finally:
        model.train(was_training)
    attn = out.attention
    assert attn is not None

    batch = inputs["subgraph_node_batch"]
    n_sub = int(inputs["subgraph_lead"].shape[0])
    counts = torch.bincount(batch, minlength=n_sub)
    offsets = torch.cat([counts.new_zeros((1,)), counts.cumsum(0)])
    pos = torch.arange(batch.numel(), device=batch.device) - offsets[batch]

    # Mean incoming attention received by each node across layers, heads, and valid queries.
    stacked = torch.stack(attn.intra_beat, dim=0)  # [L, S, H, K, K]
    mean_attn = stacked.mean(dim=(0, 2))  # [S, K, K]
    received = mean_attn.sum(dim=1) / counts.clamp(min=1).float()[:, None]  # [S, K]
    node_attn = received[batch, pos]

    return AttentionSummary(
        logits=out.logits[0].detach(),
        inter_lead_per_class=attn.inter_lead_per_class[0].detach(),
        lead_present=attn.lead_present[0].detach(),
        intra_lead_gate=attn.intra_lead_gate.detach(),
        intra_beat_node_attention=node_attn.detach(),
    )


@torch.no_grad()
def lead_tokens(model: LynxECGModel, inputs: dict[str, Any]) -> tuple[Tensor, Tensor, Tensor]:
    """Return ``(tokens [B, L, H], present [B, L], logits [B, C])`` entering ``lead_layers``."""
    captured: list[Tensor] = []
    target = model.axial.lead_layers[0] if len(model.axial.lead_layers) else model.axial.lead_norm
    hook = target.register_forward_pre_hook(lambda _module, args: captured.append(args[0]))
    was_training = model.training
    model.eval()
    try:
        logits = model(**inputs).logits
    finally:
        hook.remove()
        model.train(was_training)
    batch_size = int(inputs["batch_size"])
    present = torch.zeros((batch_size, model.num_leads), dtype=torch.bool, device=logits.device)
    present[inputs["subgraph_exam"], inputs["subgraph_lead"]] = True
    return captured[0], present, logits


@torch.no_grad()
def empty_coalition_logits(model: LynxECGModel) -> Tensor:
    pool = model.class_query_pool
    pooled = pool.queries.new_zeros((1, pool.queries.shape[0], model.hidden_channels))
    hidden = pool.mlp(pool.out(pooled))
    return ((hidden * pool.class_weight).sum(dim=-1) + pool.class_bias)[0]


@torch.no_grad()
def coalition_states(model: LynxECGModel, tokens: Tensor, present: Tensor) -> Tensor:
    axial = model.axial
    if tokens.dim() == 2:
        tokens = tokens.unsqueeze(0).expand(present.shape[0], -1, -1)
    readable = present | ~present.any(dim=1, keepdim=True)
    mask = torch.zeros(
        (present.shape[0], 1, 1, present.shape[1]), dtype=tokens.dtype, device=tokens.device
    ).masked_fill(~readable[:, None, None, :], float("-inf"))
    x = tokens
    for layer in axial.lead_layers:
        x = layer(x, mask)
    return axial.lead_norm(x)


@torch.no_grad()
def coalition_logits(model: LynxECGModel, tokens: Tensor, present: Tensor) -> Tensor:
    pool = model.class_query_pool
    empty = ~present.any(dim=1)
    logits, _ = pool(coalition_states(model, tokens, present), present | empty[:, None])
    logits[empty] = empty_coalition_logits(model).to(logits.dtype)
    return logits


def subset_masks(players: list[int], num_leads: int, device: torch.device) -> Tensor:
    n = len(players)
    codes = torch.arange(2**n, device=device)
    bits = ((codes.unsqueeze(1) >> torch.arange(n, device=device)) & 1).bool()
    masks = torch.zeros((2**n, num_leads), dtype=torch.bool, device=device)
    masks[:, players] = bits
    return masks


def exact_lead_shapley(model: LynxECGModel, tokens: Tensor, present: Tensor) -> dict[str, Any]:
    """Exact Shapley values of the present leads for every class logit of one exam."""
    players = present.nonzero().flatten().tolist()
    n = len(players)
    num_leads = present.numel()
    masks = subset_masks(players, num_leads, tokens.device)
    values = coalition_logits(model, tokens, masks).double()
    codes = torch.arange(2**n, device=tokens.device)
    bits = masks[:, players]
    size = bits.sum(1)
    weight = torch.tensor(
        [math.factorial(k) * math.factorial(n - k - 1) / math.factorial(n) for k in range(n)],
        dtype=torch.float64,
        device=tokens.device,
    )
    nan = torch.full((num_leads, values.shape[1]), float("nan"), dtype=torch.float64)
    shapley, alone, loo = nan.clone(), nan.clone(), nan.clone()
    for j, lead in enumerate(players):
        without = ~bits[:, j]
        base = codes[without]
        gain = values[base | (1 << j)] - values[base]
        shapley[lead] = (weight[size[without]].unsqueeze(1) * gain).sum(0).cpu()
        alone[lead] = values[1 << j].cpu()
        loo[lead] = values[(2**n - 1) ^ (1 << j)].cpu()
    full, empty = values[-1].cpu(), values[0].cpu()
    efficiency = float((shapley[players].sum(0) - (full - empty)).abs().max())
    return {
        "present_leads": players,
        "full_logits": full.tolist(),
        "empty_logits": empty.tolist(),
        "shapley_logit": shapley.tolist(),
        "lead_alone_logits": alone.tolist(),
        "leave_one_out_logits": loo.tolist(),
        "efficiency_error": efficiency,
    }


def pair_interactions_by_size(values: Tensor) -> Tensor:
    n = int(values.shape[0]).bit_length() - 1
    if 2**n != values.shape[0] or n < 2:
        raise ValueError("values must hold 2^n subsets of at least two players")
    codes = torch.arange(2**n, device=values.device)
    size = torch.zeros_like(codes)
    for j in range(n):
        size += (codes >> j) & 1
    out = torch.full((n - 1, n, n, values.shape[1]), float("nan"), dtype=values.dtype)
    for i in range(n):
        for j in range(i + 1, n):
            base = codes[((codes >> i) & 1 == 0) & ((codes >> j) & 1 == 0)]
            bi, bj = 1 << i, 1 << j
            delta = values[base | bi | bj] - values[base | bi] - values[base | bj] + values[base]
            total = torch.zeros((n - 1, values.shape[1]), dtype=values.dtype, device=values.device)
            total.index_add_(0, size[base], delta)
            count = torch.bincount(size[base], minlength=n - 1).to(values.dtype)
            value = (total / count.unsqueeze(1)).cpu()
            out[:, i, j] = out[:, j, i] = value
    return out


def pair_interactions(values: Tensor) -> Tensor:
    return pair_interactions_by_size(values).mean(0)


def merged_game(values: Tensor, groups: list[list[int]]) -> Tensor:
    codes = torch.zeros(2 ** len(groups), dtype=torch.long, device=values.device)
    for g, members in enumerate(groups):
        bits = sum(1 << j for j in members)
        codes += ((torch.arange(codes.numel(), device=values.device) >> g) & 1) * bits
    return values[codes]


def lead_interactions(
    model: LynxECGModel,
    tokens: Tensor,
    present: Tensor,
    territories: dict[str, list[int]],
) -> dict[str, Any]:
    players = present.nonzero().flatten().tolist()
    num_leads = present.numel()
    masks = subset_masks(players, num_leads, tokens.device)
    logits = coalition_logits(model, tokens, masks).double()
    out: dict[str, Any] = {"territories": list(territories)}
    groups = [
        [players.index(lead) for lead in leads if lead in players] for leads in territories.values()
    ]
    live = [g for g, members in enumerate(groups) if members]
    for scale, values in (("logit", logits), ("prob", torch.sigmoid(logits))):
        pairs = torch.full(
            (num_leads, num_leads, values.shape[1]), float("nan"), dtype=torch.float64
        )
        index = torch.tensor(players)
        by_size = pair_interactions_by_size(values)
        pairs[index[:, None], index[None, :]] = by_size.mean(0)
        terr = torch.full(
            (len(groups), len(groups), values.shape[1]), float("nan"), dtype=torch.float64
        )
        if len(live) >= 2:
            sub = torch.tensor(live)
            merged = pair_interactions_by_size(merged_game(values, [groups[g] for g in live]))
            terr[sub[:, None], sub[None, :]] = merged.mean(0)
        out[f"pairs_{scale}"] = pairs.tolist()
        out[f"territories_{scale}"] = terr.tolist()
    return out


@torch.no_grad()
def check_lead_factorization(model: LynxECGModel, inputs: dict[str, Any], masks: Tensor) -> float:
    """Max ``|logit|`` gap between cached lead-token coalitions and full subgraph deletion."""
    tokens, _, _ = lead_tokens(model, inputs)
    cached = coalition_logits(model, tokens[0], masks)
    worst = 0.0
    for mask, row in zip(masks, cached, strict=True):
        remove = ~mask[inputs["subgraph_lead"]]
        direct = model(**delete_subgraphs(inputs, remove)).logits[0]
        worst = max(worst, float((row - direct).abs().max()))
    return worst
