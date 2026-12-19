"""Exact 12-lead Shapley values, lead interactions, and native LYNX v3 attention extraction."""

from __future__ import annotations

import contextlib
import math
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor

from explain._inputs import validate_input_keys
from explain.ecg_taxonomy import TWELVE_LEAD_DISPLAY_NAMES
from explain.occlusion import delete_subgraphs
from models.hier_model import LynxECGModel


def _lead_indices(*names: str) -> list[int]:
    return [TWELVE_LEAD_DISPLAY_NAMES.index(name) for name in names]


CANONICAL_TERRITORIES: dict[str, list[int]] = {
    "inferior": _lead_indices("II", "III", "aVF"),
    "lateral": _lead_indices("I", "aVL", "V5", "V6"),
    "septal_anterior": _lead_indices("V1", "V2", "V3", "V4"),
    "avr": _lead_indices("aVR"),
}
RBBB_TERRITORIES: dict[str, list[int]] = {
    "precordial_right": _lead_indices("V1", "V2"),
    "lateral_s": _lead_indices("I", "V6"),
    "other": _lead_indices("II", "III", "aVR", "aVL", "aVF", "V3", "V4", "V5"),
}


@dataclass(frozen=True)
class AttentionSummary:
    """Native LYNX v3 attention maps from one forward pass over a single exam.

    ``lead_self_attn`` ``[L, L]`` is the cross-lead self-attention averaged over lead layers
    and heads (``None`` without lead layers); ``regional_gate`` ``[N]`` is the
    ``RegionalReadout`` node gate, a softmax over the nodes of each beat.
    """

    logits: Tensor
    inter_lead_per_class: Tensor
    lead_present: Tensor
    intra_lead_gate: Tensor
    intra_beat_node_attention: Tensor
    lead_self_attn: Tensor | None = None
    regional_gate: Tensor | None = None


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

    stacked = torch.stack(attn.intra_beat, dim=0)
    mean_attn = stacked.mean(dim=(0, 2))
    received = mean_attn.sum(dim=1) / counts.clamp(min=1).float()[:, None]
    node_attn = received[batch, pos]

    lead_self_attn = None
    if attn.lead_self_attn:
        lead_self_attn = torch.stack(attn.lead_self_attn, dim=0)[:, 0].mean(dim=(0, 1))
    regional_gate = attn.regional_gate.detach() if attn.regional_gate is not None else None

    return AttentionSummary(
        logits=out.logits[0].detach(),
        inter_lead_per_class=attn.inter_lead_per_class[0].detach(),
        lead_present=attn.lead_present[0].detach(),
        intra_lead_gate=attn.intra_lead_gate.detach(),
        intra_beat_node_attention=node_attn.detach(),
        lead_self_attn=lead_self_attn,
        regional_gate=regional_gate,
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


@contextlib.contextmanager
def _eval_mode(model: LynxECGModel) -> Iterator[None]:
    was_training = model.training
    model.eval()
    try:
        yield
    finally:
        model.train(was_training)


@torch.no_grad()
def empty_coalition_logits(model: LynxECGModel) -> Tensor:
    with _eval_mode(model):
        pool = model.class_query_pool
        pooled = pool.queries.new_zeros((1, pool.queries.shape[0], model.hidden_channels))
        hidden = pool.mlp(pool.out(pooled))
        return ((hidden * pool.class_weight).sum(dim=-1) + pool.class_bias)[0]


@torch.no_grad()
def coalition_states(model: LynxECGModel, tokens: Tensor, present: Tensor) -> Tensor:
    with _eval_mode(model):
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
    with _eval_mode(model):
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


def coalition_table(
    model: LynxECGModel, tokens: Tensor, present: Tensor
) -> tuple[list[int], Tensor]:
    """Return ``(present_leads, values [2^n, C] float64)`` for every subset of present leads."""
    players = present.nonzero().flatten().tolist()
    masks = subset_masks(players, present.numel(), tokens.device)
    return players, coalition_logits(model, tokens, masks).double()


def exact_lead_shapley(
    model: LynxECGModel,
    tokens: Tensor,
    present: Tensor,
    *,
    values: Tensor | None = None,
) -> dict[str, Any]:
    """Exact Shapley values of the present leads for every class logit of one exam."""
    players = present.nonzero().flatten().tolist()
    n = len(players)
    num_leads = present.numel()
    if values is None:
        masks = subset_masks(players, num_leads, tokens.device)
        values = coalition_logits(model, tokens, masks).double()
    else:
        values = values.to(device=tokens.device, dtype=torch.float64)
        if values.shape[0] != 2**n:
            raise ValueError(f"values has {values.shape[0]} coalitions, expected {2**n}")
    codes = torch.arange(2**n, device=tokens.device)
    bits = ((codes.unsqueeze(1) >> torch.arange(n, device=tokens.device)) & 1).bool()
    size = bits.sum(1)
    weight = torch.tensor(
        [math.factorial(k) * math.factorial(n - k - 1) / math.factorial(n) for k in range(n)],
        dtype=torch.float64,
        device=tokens.device,
    )
    nan = torch.full((num_leads, values.shape[1]), float("nan"), dtype=torch.float64)
    shapley, alone, loo = nan.clone(), nan.clone(), nan.clone()
    shap_dev = torch.empty((n, values.shape[1]), dtype=torch.float64, device=tokens.device)
    alone_idx = torch.tensor([1 << j for j in range(n)], dtype=torch.long, device=tokens.device)
    loo_idx = torch.tensor(
        [(2**n - 1) ^ (1 << j) for j in range(n)], dtype=torch.long, device=tokens.device
    )
    for j in range(n):
        without = ~bits[:, j]
        base = codes[without]
        gain = values[base | (1 << j)] - values[base]
        shap_dev[j] = (weight[size[without]].unsqueeze(1) * gain).sum(0)
    shap_cpu = shap_dev.cpu()
    alone_cpu = values[alone_idx].cpu()
    loo_cpu = values[loo_idx].cpu()
    for j, lead in enumerate(players):
        shapley[lead] = shap_cpu[j]
        alone[lead] = alone_cpu[j]
        loo[lead] = loo_cpu[j]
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
    out = torch.full(
        (n - 1, n, n, values.shape[1]), float("nan"), dtype=values.dtype, device=values.device
    )
    for i in range(n):
        for j in range(i + 1, n):
            base = codes[((codes >> i) & 1 == 0) & ((codes >> j) & 1 == 0)]
            bi, bj = 1 << i, 1 << j
            delta = values[base | bi | bj] - values[base | bi] - values[base | bj] + values[base]
            total = torch.zeros((n - 1, values.shape[1]), dtype=values.dtype, device=values.device)
            total.index_add_(0, size[base], delta)
            count = torch.bincount(size[base], minlength=n - 1).to(values.dtype)
            value = total / count.unsqueeze(1)
            out[:, i, j] = out[:, j, i] = value
    return out.cpu()


def pair_interactions(values: Tensor) -> Tensor:
    return pair_interactions_by_size(values).mean(0)


def empty_baseline_shift(values: Tensor) -> Tensor:
    """``values[0] / (n - 1)``: the empty coalition's share of every pair interaction ``[C]``.

    Each pair's size-0 term ``v(ij) - v(i) - v(j) + v(empty)`` carries weight ``1 / (n - 1)``
    in :func:`pair_interactions`, so the arbitrary no-lead logit shifts every pair equally.
    """
    n = int(values.shape[0]).bit_length() - 1
    if 2**n != values.shape[0] or n < 2:
        raise ValueError("values must hold 2^n subsets of at least two players")
    return values[0] / (n - 1)


def centered_pair_interactions(values: Tensor) -> Tensor:
    """Pair interactions ``[n, n, C]`` of the game with ``v(empty)`` set to zero."""
    return pair_interactions(values) - empty_baseline_shift(values).cpu()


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
    *,
    values: Tensor | None = None,
    include_pairs: bool = True,
) -> dict[str, Any]:
    players = present.nonzero().flatten().tolist()
    n = len(players)
    num_leads = present.numel()
    if values is None:
        masks = subset_masks(players, num_leads, tokens.device)
        logits = coalition_logits(model, tokens, masks).double()
    else:
        logits = values.to(device=tokens.device, dtype=torch.float64)
        if logits.shape[0] != 2**n:
            raise ValueError(f"values has {logits.shape[0]} coalitions, expected {2**n}")
    out: dict[str, Any] = {"territories": list(territories)}
    groups = [
        [players.index(lead) for lead in leads if lead in players] for leads in territories.values()
    ]
    live = [g for g, members in enumerate(groups) if members]
    for scale, table in (("logit", logits), ("prob", torch.sigmoid(logits))):
        if include_pairs:
            pairs = torch.full(
                (num_leads, num_leads, table.shape[1]), float("nan"), dtype=torch.float64
            )
            index = torch.tensor(players)
            by_size = pair_interactions_by_size(table)
            pairs[index[:, None], index[None, :]] = by_size.mean(0)
            shift = empty_baseline_shift(table).cpu()
            out[f"pairs_{scale}"] = pairs.tolist()
            out[f"pairs_centered_{scale}"] = (pairs - shift).tolist()
            out[f"empty_baseline_shift_{scale}"] = shift.tolist()
        terr = torch.full(
            (len(groups), len(groups), table.shape[1]), float("nan"), dtype=torch.float64
        )
        terr_shift = torch.full((table.shape[1],), float("nan"), dtype=torch.float64)
        if len(live) >= 2:
            sub = torch.tensor(live)
            merged_values = merged_game(table, [groups[g] for g in live])
            terr[sub[:, None], sub[None, :]] = pair_interactions_by_size(merged_values).mean(0)
            terr_shift = empty_baseline_shift(merged_values).cpu()
        out[f"territories_{scale}"] = terr.tolist()
        out[f"territories_centered_{scale}"] = (terr - terr_shift).tolist()
        out[f"territory_empty_baseline_shift_{scale}"] = terr_shift.tolist()
    return out


def sample_coalition_masks(
    present: Tensor,
    *,
    n_singletons: int = 3,
    n_pairs: int = 4,
    n_random: int = 4,
    seed: int = 0,
) -> Tensor:
    """Distinct non-empty lead subsets ``[M, L]`` of ``present`` for a factorization check.

    Draws up to ``n_singletons`` single leads, ``n_pairs`` lead pairs, and ``n_random`` subsets
    of uniform size in ``[1, n - 1]`` from the ``n`` present leads, dropping repeats.
    """
    if present.dim() == 2 and present.shape[0] == 1:
        present = present[0]
    if present.dim() != 1 or present.dtype != torch.bool:
        raise ValueError("present must be a bool [L] (or [1, L]) lead mask")
    players = present.nonzero().flatten().cpu()
    n = players.numel()
    if n == 0:
        raise ValueError("present has no leads")
    num_leads = present.numel()
    gen = torch.Generator().manual_seed(seed)
    chosen: list[tuple[int, ...]] = []

    def add(members: list[int]) -> None:
        key = tuple(sorted(members))
        if key not in chosen:
            chosen.append(key)

    for j in torch.randperm(n, generator=gen)[: min(n_singletons, n)].tolist():
        add([int(players[j])])
    if n >= 2:
        pairs = [(a, b) for a in range(n) for b in range(a + 1, n)]
        for p in torch.randperm(len(pairs), generator=gen)[: min(n_pairs, len(pairs))].tolist():
            add([int(players[pairs[p][0]]), int(players[pairs[p][1]])])
        for _ in range(n_random):
            size = int(torch.randint(1, n, (1,), generator=gen))
            add(players[torch.randperm(n, generator=gen)[:size]].tolist())
    if not chosen:
        raise ValueError("no coalition requested")
    masks = torch.zeros((len(chosen), num_leads), dtype=torch.bool)
    for row, members in enumerate(chosen):
        masks[row, list(members)] = True
    return masks.to(present.device)


@torch.no_grad()
def check_lead_factorization(
    model: LynxECGModel,
    inputs: dict[str, Any],
    masks: Tensor | None = None,
    *,
    seed: int = 0,
) -> float:
    """Max ``|logit|`` gap between cached lead-token coalitions and full subgraph deletion.

    Without ``masks`` the coalitions come from :func:`sample_coalition_masks`.
    """
    with _eval_mode(model):
        tokens, present, _ = lead_tokens(model, inputs)
        if masks is None:
            masks = sample_coalition_masks(present[0], seed=seed)
        cached = coalition_logits(model, tokens[0], masks)
        worst = 0.0
        for mask, row in zip(masks, cached, strict=True):
            remove = ~mask[inputs["subgraph_lead"]]
            direct = model(**delete_subgraphs(inputs, remove)).logits[0]
            worst = max(worst, float((row - direct).abs().max()))
        return worst
