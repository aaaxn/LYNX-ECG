"""Audit native LYNX v3 attention against exact lead and regional Shapley games.

Lead audit: rank the present leads by ``ClassQueryPool`` attention, by exact lead Shapley, and
by random permutations, then score each ranking with exact deletion and insertion curves of the
cached lead game (:func:`explain.lead_game.coalition_logits`). A faithful ranking drops the
target logit fast on deletion (low AUC) and raises it fast on insertion (high AUC).

Regional audit: compare the attention mass and lift that nodes in the PR, QRS, and T windows
receive with the exact eight-state regional Shapley contributions.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch
from scipy.stats import rankdata
from torch import Tensor

from explain.ecg_taxonomy import REGION_ORDER, ECGRegion
from explain.lead_game import coalition_logits
from explain.region_intervention import RegionNodeMasks
from models.hier_model import LynxECGModel


@dataclass(frozen=True)
class LeadFaithfulnessResult:
    """Agreement of lead attention with exact lead Shapley, and their deletion/insertion AUCs.

    AUCs are trapezoidal over the fraction of present leads removed (deletion) or added
    (insertion), so they lie on the logit scale and compare across exams with different lead
    counts. Curves have ``n + 1`` points for ``n`` present leads.
    """

    spearman_rho: float
    top1_match: bool
    top3_overlap: float
    deletion_auc_attn: float
    deletion_auc_shapley: float
    deletion_auc_random: float
    insertion_auc_attn: float
    insertion_auc_shapley: float
    insertion_auc_random: float
    deletion_curve_attn: list[float]
    insertion_curve_attn: list[float]


@dataclass(frozen=True)
class RegionalFaithfulnessResult:
    """Attention ``mass`` (share of all node scores) and ``lift`` (mass over node share)."""

    mass: dict[str, float]
    lift: dict[str, float]
    shapley: dict[str, float]
    mass_leader: str
    lift_leader: str
    shapley_leader: str
    mass_leader_agrees: bool
    lift_leader_agrees: bool
    spearman_rho_mass: float
    spearman_rho_lift: float


def spearman_rho(a: np.ndarray, b: np.ndarray) -> float:
    """Spearman correlation with average ranks for ties; NaN if either side is constant."""
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError("spearman_rho expects two 1-D arrays of one length")
    if a.size < 2:
        return math.nan
    ra, rb = rankdata(a), rankdata(b)
    ra, rb = ra - ra.mean(), rb - rb.mean()
    denom = math.sqrt(float((ra * ra).sum() * (rb * rb).sum()))
    return float((ra * rb).sum() / denom) if denom > 0 else math.nan


def normalized_auc(curve: Tensor) -> float:
    """Trapezoidal area of ``curve`` over ``[0, 1]`` with evenly spaced points."""
    if curve.numel() < 2:
        raise ValueError("a curve needs at least two points")
    return float(torch.trapezoid(curve.double(), dx=1.0 / (curve.numel() - 1)))


def ranked_masks(players: Tensor, order: Tensor, num_leads: int) -> tuple[Tensor, Tensor]:
    """Deletion and insertion masks ``[n + 1, L]`` for ``players`` ranked by ``order``.

    Deletion row ``k`` holds every player but the first ``k`` in ``order``; insertion row
    ``k`` holds only those first ``k``.
    """
    n = players.numel()
    rank = torch.empty(n, dtype=torch.long)
    rank[order] = torch.arange(n)
    inserted = rank.unsqueeze(0) < torch.arange(n + 1).unsqueeze(1)
    deletion = torch.zeros((n + 1, num_leads), dtype=torch.bool)
    insertion = torch.zeros((n + 1, num_leads), dtype=torch.bool)
    deletion[:, players] = ~inserted
    insertion[:, players] = inserted
    return deletion, insertion


def descending(scores: Tensor) -> Tensor:
    return torch.sort(scores, descending=True, stable=True).indices


@torch.no_grad()
def evaluate_lead_faithfulness(
    model: LynxECGModel,
    tokens: Tensor,
    present: Tensor,
    lead_attention_1d: Tensor,
    shapley_1d: Tensor,
    *,
    target_class: int,
    n_random: int = 16,
    seed: int = 0,
    coalition_values: Tensor | None = None,
) -> LeadFaithfulnessResult:
    """Score attention against exact lead Shapley on one exam and one class.

    ``tokens`` ``[L, H]`` (or ``[1, L, H]``) and ``present`` ``[L]`` come from
    :func:`explain.lead_game.lead_tokens`; ``lead_attention_1d`` and ``shapley_1d`` are ``[L]``
    scores of which only the present leads are read. When ``coalition_values`` ``[2^n, C]``
    from :func:`explain.lead_game.coalition_table` is supplied, curve points are indexed
    directly without running the lead transformer again.
    """
    if tokens.dim() == 3:
        if tokens.shape[0] != 1:
            raise ValueError("evaluate_lead_faithfulness scores one exam")
        tokens = tokens[0]
    if present.dim() == 2 and present.shape[0] == 1:
        present = present[0]
    num_leads = present.numel()
    if lead_attention_1d.shape != (num_leads,) or shapley_1d.shape != (num_leads,):
        raise ValueError("lead_attention_1d and shapley_1d must be [L] like present")
    if n_random < 1:
        raise ValueError("n_random must be positive")
    players = present.cpu().nonzero().flatten()
    n = players.numel()
    if n == 0:
        raise ValueError("present has no leads")
    attn = lead_attention_1d.detach().double().cpu()[players]
    shap = shapley_1d.detach().double().cpu()[players]
    if not (torch.isfinite(attn).all() and torch.isfinite(shap).all()):
        raise ValueError("attention and Shapley scores of present leads must be finite")

    gen = torch.Generator().manual_seed(seed)
    orders = [descending(attn), descending(shap)]
    orders += [torch.randperm(n, generator=gen) for _ in range(n_random)]
    deletion, insertion = zip(
        *(ranked_masks(players, order, num_leads) for order in orders), strict=True
    )
    masks = torch.cat([*deletion, *insertion])
    if coalition_values is not None:
        if coalition_values.shape[0] != 2**n:
            raise ValueError(
                f"coalition_values has {coalition_values.shape[0]} rows, expected {2**n}"
            )
        bit_weights = 1 << torch.arange(n, dtype=torch.long)
        codes = (masks[:, players].long() * bit_weights.unsqueeze(0)).sum(dim=1)
        table_col = coalition_values[:, target_class].detach().double().cpu()
        values = table_col[codes]
    else:
        values = (
            coalition_logits(model, tokens, masks.to(present.device))[:, target_class]
            .double()
            .cpu()
        )
    curves = values.view(2, len(orders), n + 1)
    del_curves, ins_curves = curves[0], curves[1]

    top_attn, top_shap = orders[0][:3].tolist(), orders[1][:3].tolist()
    return LeadFaithfulnessResult(
        spearman_rho=spearman_rho(attn.numpy(), shap.numpy()),
        top1_match=top_attn[0] == top_shap[0],
        top3_overlap=len(set(top_attn) & set(top_shap)) / min(3, n),
        deletion_auc_attn=normalized_auc(del_curves[0]),
        deletion_auc_shapley=normalized_auc(del_curves[1]),
        deletion_auc_random=normalized_auc(del_curves[2:].mean(0)),
        insertion_auc_attn=normalized_auc(ins_curves[0]),
        insertion_auc_shapley=normalized_auc(ins_curves[1]),
        insertion_auc_random=normalized_auc(ins_curves[2:].mean(0)),
        deletion_curve_attn=del_curves[0].tolist(),
        insertion_curve_attn=ins_curves[0].tolist(),
    )


def _leader(values: Mapping[str, float]) -> str:
    finite = [(v, k) for k, v in values.items() if math.isfinite(v)]
    if not finite:
        return ""
    finite.sort(key=lambda pair: pair[0], reverse=True)
    if len(finite) >= 2 and finite[0][0] == finite[1][0]:
        return ""
    return finite[0][1]


def evaluate_regional_faithfulness(
    node_scores: Tensor,
    masks: RegionNodeMasks,
    regional_shapley: Mapping[str, float],
    *,
    direction: Literal["positive", "rule_out"] = "positive",
) -> RegionalFaithfulnessResult:
    """Compare per-region node attention with exact regional Shapley contributions.

    ``node_scores`` ``[N]`` are non-negative node attentions (for example
    ``AttentionSummary.intra_beat_node_attention`` or ``regional_gate``); mass is taken over
    all nodes, including those outside the three windows. Under ``direction='rule_out'``,
    attention is compared against negated Shapley contributions (strongest negative deletion
    effect ranks first) while ``shapley`` keeps its original sign.
    """
    if direction not in ("positive", "rule_out"):
        raise ValueError(f"direction must be 'positive' or 'rule_out', got {direction!r}")
    if node_scores.shape != masks.pr.shape:
        raise ValueError("node_scores must be [N] like the region masks")
    scores = node_scores.detach().double().cpu()
    if not torch.isfinite(scores).all() or bool((scores < 0).any()):
        raise ValueError("node_scores must be finite and non-negative")
    missing = set(REGION_ORDER) - regional_shapley.keys()
    if missing:
        raise ValueError(f"regional_shapley misses regions: {sorted(missing)}")
    total = float(scores.sum())
    if total <= 0:
        raise ValueError("node_scores sum to zero")
    num_nodes = scores.numel()

    mass: dict[str, float] = {}
    lift: dict[str, float] = {}
    for region in REGION_ORDER:
        mask = masks[ECGRegion(region)].cpu()
        mass[region] = float(scores[mask].sum()) / total
        share = int(mask.sum()) / num_nodes
        lift[region] = mass[region] / share if share > 0 else math.nan
    shapley = {region: float(regional_shapley[region]) for region in REGION_ORDER}
    sign = -1.0 if direction == "rule_out" else 1.0
    ranked_shapley = {region: sign * shapley[region] for region in REGION_ORDER}

    shap_arr = np.array([ranked_shapley[r] for r in REGION_ORDER])
    mass_arr = np.array([mass[r] for r in REGION_ORDER])
    lift_arr = np.array([lift[r] for r in REGION_ORDER])
    has_lift = np.isfinite(lift_arr)
    mass_leader, lift_leader, shap_leader = (
        _leader(mass),
        _leader(lift),
        _leader(ranked_shapley),
    )
    return RegionalFaithfulnessResult(
        mass=mass,
        lift=lift,
        shapley=shapley,
        mass_leader=mass_leader,
        lift_leader=lift_leader,
        shapley_leader=shap_leader,
        mass_leader_agrees=bool(mass_leader and shap_leader and mass_leader == shap_leader),
        lift_leader_agrees=bool(lift_leader and shap_leader and lift_leader == shap_leader),
        spearman_rho_mass=spearman_rho(mass_arr, shap_arr),
        spearman_rho_lift=spearman_rho(lift_arr[has_lift], shap_arr[has_lift]),
    )
