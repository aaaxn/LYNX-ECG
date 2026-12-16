"""Exact Shapley values of the 12 leads for a model with the axial phase 2.

Every lead is encoded alone up to the lead tokens that enter ``lead_layers``;
``lead_layers`` and the class-query pool mask the absent leads. So the logits of
a lead subset follow from the lead tokens of the full exam: run ``lead_layers``,
``lead_norm`` and the class-query pool with the other leads masked. They equal
the logits of the exam with the other leads' beat graphs deleted
(:func:`check_lead_factorization`).

The empty subset has no lead to attend to, and the model's softmax over no lead is
undefined. Its value is the class-query pool's output for a pooled vector of
zeros, which is what each class query reads when no lead adds to its sum. It is
the same for every exam and uses no reference data, so the Shapley values of an
exam add up to its full logit minus one constant per class.
"""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import Tensor

from explain.occlusion import delete_subgraphs
from explain.ood import LeadTokenReference
from models.hier_model import LynxECGModel


@torch.no_grad()
def lead_tokens(model: LynxECGModel, inputs: dict[str, Any]) -> tuple[Tensor, Tensor, Tensor]:
    """Return ``(tokens [B, L, H], present [B, L], logits [B, C])`` from one forward.

    ``tokens`` are the lead embeddings as they enter the first lead layer.
    """
    assert model.axial is not None and model.class_query_pool is not None
    captured: list[Tensor] = []
    hook = model.axial.lead_layers[0].register_forward_pre_hook(
        lambda _module, args: captured.append(args[0])
    )
    try:
        logits = model(**inputs).logits
    finally:
        hook.remove()
    batch_size = int(inputs["batch_size"])
    present = torch.zeros((batch_size, model.num_leads), dtype=torch.bool, device=logits.device)
    present[inputs["subgraph_exam"], inputs["subgraph_lead"]] = True
    return captured[0], present, logits


@torch.no_grad()
def empty_coalition_logits(model: LynxECGModel) -> Tensor:
    """Logits ``[C]`` of the class-query pool for a pooled vector of zeros."""
    pool = model.class_query_pool
    assert pool is not None
    pooled = pool.queries.new_zeros((1, pool.queries.shape[0], model.hidden_channels))
    hidden = pool.mlp(pool.out(pooled))
    return ((hidden * pool.class_weight).sum(dim=-1) + pool.class_bias)[0]


@torch.no_grad()
def coalition_states(model: LynxECGModel, tokens: Tensor, present: Tensor) -> Tensor:
    """Lead states ``[M, L, H]`` after ``lead_layers`` and ``lead_norm`` for lead subsets
    ``present`` ``[M, L]`` given lead ``tokens`` ``[M, L, H]`` (or ``[L, H]``, shared by all
    subsets). The rows of an empty subset attend to every lead and are never read."""
    axial = model.axial
    assert axial is not None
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
    """Logits ``[M, C]`` of lead subsets ``present`` ``[M, L]`` given lead ``tokens``
    ``[M, L, H]`` (or ``[L, H]``, shared by all subsets)."""
    pool = model.class_query_pool
    assert pool is not None
    empty = ~present.any(dim=1)
    logits, _ = pool(coalition_states(model, tokens, present), present | empty[:, None])
    logits[empty] = empty_coalition_logits(model).to(logits.dtype)
    return logits


def subset_masks(players: list[int], num_leads: int, device: torch.device) -> Tensor:
    """All ``2^n`` subsets of ``players`` as ``[2^n, L]`` masks; bit ``j`` of row ``r``
    says whether ``players[j]`` is in subset ``r``."""
    n = len(players)
    codes = torch.arange(2**n, device=device)
    bits = ((codes.unsqueeze(1) >> torch.arange(n, device=device)) & 1).bool()
    masks = torch.zeros((2**n, num_leads), dtype=torch.bool, device=device)
    masks[:, players] = bits
    return masks


def exact_lead_shapley(model: LynxECGModel, tokens: Tensor, present: Tensor) -> dict[str, Any]:
    """Exact Shapley values of the present leads for every class logit of one exam.

    ``tokens`` ``[L, H]`` and ``present`` ``[L]`` belong to one exam. Absent leads get
    NaN. Also returns the subset values the paper reads: each lead alone and each
    lead left out.
    """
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
    """Pair interaction terms of a game ``[n - 1, n, n, C]``, by the size of the subset
    the pair joins.

    ``values`` ``[2^n, C]`` holds the value of each subset, bit ``j`` of the row index
    saying whether player ``j`` is in it. Row ``s`` holds, for players ``i`` and ``j``,
    the mean over the subsets ``S`` of size ``s`` without them of
    ``v(S+ij) - v(S+i) - v(S+j) + v(S)``. Row 0 is the pair alone against the empty
    game; row ``n - 2`` is the pair against all other players present. The diagonal is
    NaN.
    """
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
    """Shapley interaction index ``[n, n, C]`` of every player pair of a game.

    For players ``i`` and ``j`` the index is the weighted mean over subsets ``S``
    without them of ``v(S+ij) - v(S+i) - v(S+j) + v(S)``, with weight
    ``|S|! (n-|S|-2)! / (n-1)!`` (Grabisch and Roubens 1999). Each subset size gets the
    same total weight, so the index is the mean over sizes of
    :func:`pair_interactions_by_size`. It is positive when the pair adds more together
    than apart (the players complement each other) and negative when either one alone
    gives most of what the two give (they substitute). The diagonal is NaN.
    """
    return pair_interactions_by_size(values).mean(0)


def merged_game(values: Tensor, groups: list[list[int]]) -> Tensor:
    """Values ``[2^g, C]`` of the game whose players are ``groups`` of the players of
    ``values`` (bit positions), each group present or absent as a whole."""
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
    reference: LeadTokenReference | None = None,
) -> dict[str, Any]:
    """Pair interactions of the 12-lead game and of the game of lead ``territories``
    for every class, on the logit and on the probability scale, for one exam, and on the
    logit scale also by the size of the subset the pair joins
    (:func:`pair_interactions_by_size`).

    ``tokens`` ``[L, H]`` and ``present`` ``[L]`` belong to one exam. Pairs with an absent
    lead, and territories with no present lead, get NaN. With ``reference`` (fitted on
    the lead states of full validation exams, :func:`coalition_states`), also the
    mean distance of each subset's lead states from it, by subset size, over the
    distance of the full exam.
    """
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
        terr_by_size = torch.full(
            (max(len(live) - 1, 0), len(groups), len(groups), values.shape[1]),
            float("nan"),
            dtype=torch.float64,
        )
        if len(live) >= 2:
            sub = torch.tensor(live)
            merged = pair_interactions_by_size(merged_game(values, [groups[g] for g in live]))
            terr[sub[:, None], sub[None, :]] = merged.mean(0)
            terr_by_size[:, sub[:, None], sub[None, :]] = merged
        out[f"pairs_{scale}"] = pairs.tolist()
        out[f"territories_{scale}"] = terr.tolist()
        if scale == "logit":
            pairs_by_size = torch.full(
                (len(players) - 1, num_leads, num_leads, values.shape[1]),
                float("nan"),
                dtype=torch.float64,
            )
            pairs_by_size[:, index[:, None], index[None, :]] = by_size
            out["pairs_logit_by_size"] = pairs_by_size.numpy().round(5).tolist()
            out["territories_logit_by_size"] = terr_by_size.numpy().round(5).tolist()
    if reference is not None:
        d = reference.distance(coalition_states(model, tokens, masks), masks)
        size = masks.sum(1)
        full = d[-1].clamp(min=1e-12)
        out["state_distance_by_size"] = [
            float((d[size == k] / full).mean()) for k in range(1, len(players) + 1)
        ]
    return out


@torch.no_grad()
def check_lead_factorization(model: LynxECGModel, inputs: dict[str, Any], masks: Tensor) -> float:
    """Max ``|logit|`` gap between the subset logits from cached lead tokens and the
    logits after deleting the other leads' beat graphs, for the non-empty subsets
    ``masks`` ``[M, L]`` of one exam."""
    tokens, _, _ = lead_tokens(model, inputs)
    cached = coalition_logits(model, tokens[0], masks)
    worst = 0.0
    for mask, row in zip(masks, cached, strict=True):
        remove = ~mask[inputs["subgraph_lead"]]
        direct = model(**delete_subgraphs(inputs, remove)).logits[0]
        worst = max(worst, float((row - direct).abs().max()))
    return worst
