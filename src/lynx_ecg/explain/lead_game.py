"""Exact 12-lead Shapley values and interactions, and the model's own attention maps.

The lead game caches the lead tokens of one exam and replays only the cross-lead layers and the
class pool for each subset of leads. A coalition table ``[2^n, C]`` holds row ``code`` for the
subset whose bit ``j`` keeps the ``j``-th present lead.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import torch
from torch import Tensor

from lynx_ecg.explain.occlusion import delete_subgraphs
from lynx_ecg.explain.regions import LEAD_NAMES
from lynx_ecg.model.lynx import LynxECGModel


def _leads(*names: str) -> list[int]:
    return [LEAD_NAMES.index(name) for name in names]


CANONICAL_TERRITORIES = {
    "inferior": _leads("II", "III", "aVF"),
    "lateral": _leads("I", "aVL", "V5", "V6"),
    "septal_anterior": _leads("V1", "V2", "V3", "V4"),
    "avr": _leads("aVR"),
}
RBBB_TERRITORIES = {
    "precordial_right": _leads("V1", "V2"),
    "lateral_s": _leads("I", "V6"),
    "other": _leads("II", "III", "aVR", "aVL", "aVF", "V3", "V4", "V5"),
}


@torch.no_grad()
def attention_maps(model: LynxECGModel, inputs: dict[str, Any]) -> dict[str, Tensor | None]:
    """Attention of one forward pass over a single exam.

    ``inter_lead_per_class`` ``[C, L]`` are the class pool weights, ``lead_self_attn`` ``[L, L]``
    the cross-lead self-attention averaged over layers and heads, ``intra_beat`` ``[N]`` the
    attention each node receives in its beat, and ``regional_gate`` ``[N]`` the readout gate.
    """
    attn = model(**inputs, return_attention=True).attention
    assert attn is not None
    intra_beat = None
    if attn.intra_beat:
        batch = inputs["subgraph_node_batch"]
        counts = torch.bincount(batch, minlength=inputs["subgraph_lead"].shape[0])
        position = (
            torch.arange(batch.numel(), device=batch.device) - (counts.cumsum(0) - counts)[batch]
        )
        mean = torch.stack(attn.intra_beat, dim=0).mean(dim=(0, 2))
        intra_beat = (mean.sum(dim=1) / counts.clamp(min=1).float()[:, None])[batch, position]
    lead_self_attn = None
    if attn.lead_self_attn:
        lead_self_attn = torch.stack(attn.lead_self_attn, dim=0)[:, 0].mean(dim=(0, 1))
    return {
        "inter_lead_per_class": attn.inter_lead_per_class[0],
        "lead_present": attn.lead_present[0].bool(),
        "lead_self_attn": lead_self_attn,
        "intra_beat": intra_beat,
        "regional_gate": attn.regional_gate,
    }


@torch.no_grad()
def lead_tokens(model: LynxECGModel, inputs: dict[str, Any]) -> tuple[Tensor, Tensor]:
    """``(tokens [L, H], present [L])`` of a single exam, as they enter the cross-lead layers."""
    captured: list[Tensor] = []
    target = model.axial.lead_layers[0] if len(model.axial.lead_layers) else model.axial.lead_norm
    hook = target.register_forward_pre_hook(lambda _module, args: captured.append(args[0]))
    try:
        model(**inputs)
    finally:
        hook.remove()
    present = torch.zeros(model.num_leads, dtype=torch.bool, device=captured[0].device)
    present[inputs["subgraph_lead"]] = True
    return captured[0][0], present


@torch.no_grad()
def coalition_logits(model: LynxECGModel, tokens: Tensor, present: Tensor) -> Tensor:
    """Logits ``[M, C]`` of the lead subsets ``present`` ``[M, L]``; no lead means empty pooling."""
    readable = present | ~present.any(dim=1, keepdim=True)
    mask = torch.zeros_like(readable, dtype=tokens.dtype).masked_fill(~readable, float("-inf"))
    x = tokens.unsqueeze(0).expand(present.shape[0], -1, -1)
    for layer in model.axial.lead_layers:
        x, _ = layer(x, mask[:, None, None, :])
    return model.class_query_pool(model.axial.lead_norm(x), present)[0]


def _subset_bits(n: int, device: torch.device) -> Tensor:
    codes = torch.arange(2**n, device=device)
    return ((codes.unsqueeze(1) >> torch.arange(n, device=device)) & 1).bool()


def subset_masks(players: Sequence[int], num_leads: int, device: torch.device) -> Tensor:
    masks = torch.zeros((2 ** len(players), num_leads), dtype=torch.bool, device=device)
    masks[:, list(players)] = _subset_bits(len(players), device)
    return masks


def coalition_table(model: LynxECGModel, tokens: Tensor, present: Tensor) -> Tensor:
    """Float64 logits ``[2^n, C]`` of every subset of the present leads."""
    players = present.nonzero().flatten().tolist()
    masks = subset_masks(players, present.numel(), tokens.device)
    return coalition_logits(model, tokens, masks).double()


def exact_lead_shapley(values: Tensor) -> dict[str, Any]:
    """Shapley values ``[n, C]`` of a coalition table, with the single-lead games around them."""
    n = values.shape[0].bit_length() - 1
    bits = _subset_bits(n, values.device)
    codes = torch.arange(2**n, device=values.device)
    size = bits.sum(1)
    weight = torch.tensor(
        [math.factorial(k) * math.factorial(n - k - 1) / math.factorial(n) for k in range(n)],
        dtype=torch.float64,
        device=values.device,
    )
    shapley = torch.empty((n, values.shape[1]), dtype=torch.float64, device=values.device)
    for j in range(n):
        base = codes[~bits[:, j]]
        gain = values[base | (1 << j)] - values[base]
        shapley[j] = (weight[size[base]].unsqueeze(1) * gain).sum(0)
    shapley, full, empty = shapley.cpu(), values[-1].cpu(), values[0].cpu()
    single = 1 << torch.arange(n, device=values.device)
    return {
        "full": full,
        "empty": empty,
        "shapley": shapley,
        "alone": values[single].cpu(),
        "leave_one_out": values[(2**n - 1) ^ single].cpu(),
        "efficiency_error": float((shapley.sum(0) - (full - empty)).abs().max()),
    }


def pair_interactions_by_size(values: Tensor) -> Tensor:
    """``[n - 1, n, n, C]`` mean second difference of each pair, by context size."""
    n = values.shape[0].bit_length() - 1
    if n < 2:
        raise ValueError("values must hold 2^n subsets of at least two players")
    bits = _subset_bits(n, values.device)
    codes = torch.arange(2**n, device=values.device)
    size = bits.sum(1)
    out = torch.full(
        (n - 1, n, n, values.shape[1]), float("nan"), dtype=values.dtype, device=values.device
    )
    for i in range(n):
        for j in range(i + 1, n):
            base = codes[~bits[:, i] & ~bits[:, j]]
            bi, bj = 1 << i, 1 << j
            delta = values[base | bi | bj] - values[base | bi] - values[base | bj] + values[base]
            total = values.new_zeros((n - 1, values.shape[1]))
            total.index_add_(0, size[base], delta)
            count = torch.bincount(size[base], minlength=n - 1).to(values.dtype)
            out[:, i, j] = out[:, j, i] = total / count.unsqueeze(1)
    return out.cpu()


def pair_interactions(values: Tensor) -> tuple[Tensor, Tensor]:
    """Shapley interaction index ``[n, n, C]`` and the empty coalition's share of each pair.

    The size-0 term of every pair carries weight ``1 / (n - 1)``, so the arbitrary no-lead
    logit ``values[0]`` shifts all pairs by ``values[0] / (n - 1)``.
    """
    by_size = pair_interactions_by_size(values)
    return by_size.mean(0), (values[0] / by_size.shape[0]).cpu()


def merged_game(values: Tensor, groups: Sequence[Sequence[int]]) -> Tensor:
    """The game whose players are ``groups`` of the original players."""
    codes = torch.zeros(2 ** len(groups), dtype=torch.long, device=values.device)
    for g, members in enumerate(groups):
        selected = (torch.arange(codes.numel(), device=values.device) >> g) & 1
        codes += selected * sum(1 << j for j in members)
    return values[codes]


def lead_interactions(
    values: Tensor,
    present: Tensor,
    territories: dict[str, list[int]],
    *,
    include_pairs: bool = True,
) -> dict[str, Any]:
    """Lead-by-lead and territory-by-territory interactions on the logit and probability scales."""
    players = present.nonzero().flatten().tolist()
    num_leads = present.numel()
    out: dict[str, Any] = {"territories": list(territories)}
    groups = [
        [players.index(lead) for lead in leads if lead in players] for leads in territories.values()
    ]
    live = [g for g, members in enumerate(groups) if members]
    for scale, table in (("logit", values), ("prob", torch.sigmoid(values))):
        nan = float("nan")
        if include_pairs:
            pairs = torch.full((num_leads, num_leads, table.shape[1]), nan, dtype=torch.float64)
            index = torch.tensor(players)
            among_present, shift = pair_interactions(table)
            pairs[index[:, None], index[None, :]] = among_present
            out[f"pairs_{scale}"] = pairs.tolist()
            out[f"pairs_centered_{scale}"] = (pairs - shift).tolist()
            out[f"empty_baseline_shift_{scale}"] = shift.tolist()
        merged = torch.full((len(groups), len(groups), table.shape[1]), nan, dtype=torch.float64)
        shift = torch.full((table.shape[1],), nan, dtype=torch.float64)
        if len(live) >= 2:
            sub = torch.tensor(live)
            among_live, shift = pair_interactions(merged_game(table, [groups[g] for g in live]))
            merged[sub[:, None], sub[None, :]] = among_live
        out[f"territories_{scale}"] = merged.tolist()
        out[f"territories_centered_{scale}"] = (merged - shift).tolist()
        out[f"territory_empty_baseline_shift_{scale}"] = shift.tolist()
    return out


def sample_coalition_masks(present: Tensor, *, seed: int = 0) -> Tensor:
    """Distinct non-empty lead subsets ``[M, L]``: up to 3 singles, 4 pairs and 4 random sizes."""
    players = present.nonzero().flatten().cpu()
    n = players.numel()
    gen = torch.Generator().manual_seed(seed)
    chosen: dict[tuple[int, ...], None] = {}

    def add(members: list[int]) -> None:
        chosen[tuple(sorted(members))] = None

    for j in torch.randperm(n, generator=gen)[:3].tolist():
        add([int(players[j])])
    if n >= 2:
        pairs = [(a, b) for a in range(n) for b in range(a + 1, n)]
        for p in torch.randperm(len(pairs), generator=gen)[:4].tolist():
            add([int(players[pairs[p][0]]), int(players[pairs[p][1]])])
        for _ in range(4):
            size = int(torch.randint(1, n, (1,), generator=gen))
            add(players[torch.randperm(n, generator=gen)[:size]].tolist())
    masks = torch.zeros((len(chosen), present.numel()), dtype=torch.bool)
    for row, members in enumerate(chosen):
        masks[row, list(members)] = True
    return masks.to(present.device)


@torch.no_grad()
def check_lead_factorization(
    model: LynxECGModel, inputs: dict[str, Any], tokens: Tensor, masks: Tensor
) -> float:
    """Largest logit gap between cached coalitions and really deleting the other leads' beats."""
    cached = coalition_logits(model, tokens, masks)
    worst = 0.0
    for mask, row in zip(masks, cached, strict=True):
        direct = model(**delete_subgraphs(inputs, ~mask[inputs["subgraph_lead"]])).logits[0]
        worst = max(worst, float((row - direct).abs().max()))
    return worst
