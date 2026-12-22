"""Compare LYNX-ECG attention with exact lead and regional Shapley values.

A faithful lead ranking drops the target logit fast on deletion (low AUC) and raises it fast on
insertion (high AUC). The regional audit sets the attention in the PR, QRS and T windows against
the exact regional Shapley contributions.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
from scipy.stats import rankdata
from torch import Tensor

from lynx_ecg.explain.regions import REGION_ORDER
from lynx_ecg.explain.stats import leader

RANDOM_ORDERS = 16


def spearman_rho(a: np.ndarray, b: np.ndarray) -> float:
    """Spearman correlation with average ranks for ties; NaN if either side is constant."""
    if a.size < 2:
        return math.nan
    ra, rb = rankdata(a), rankdata(b)
    ra, rb = ra - ra.mean(), rb - rb.mean()
    denom = math.sqrt(float((ra * ra).sum() * (rb * rb).sum()))
    return float((ra * rb).sum() / denom) if denom > 0 else math.nan


def _area(curve: Tensor) -> float:
    return float(torch.trapezoid(curve, dx=1.0 / (curve.numel() - 1)))


def lead_faithfulness(
    values: Tensor, attention: Tensor, shapley: Tensor, *, target_class: int, seed: int = 0
) -> dict[str, Any]:
    """Deletion and insertion curves of the lead rankings, read from the coalition table.

    ``values`` is ``[2^n, C]``; ``attention`` and ``shapley`` are ``[n]`` over the present leads.
    AUCs are over the fraction of leads removed or added, so they stay on the logit scale.
    """
    attention = attention.detach().double().cpu()
    shapley = shapley.detach().double().cpu()
    n = attention.numel()
    gen = torch.Generator().manual_seed(seed)
    orders = [
        torch.sort(scores, descending=True, stable=True).indices for scores in (attention, shapley)
    ]
    orders += [torch.randperm(n, generator=gen) for _ in range(RANDOM_ORDERS)]
    table = values[:, target_class].detach().double().cpu()
    ranks = torch.stack([torch.argsort(order) for order in orders])
    # Row k of an insertion curve holds the k best-ranked leads.
    inserted = ranks[:, None, :] < torch.arange(n + 1)[None, :, None]
    codes = (inserted.long() << torch.arange(n)).sum(dim=-1)
    insertion, deletion = table[codes], table[(2**n - 1) - codes]
    top_attention, top_shapley = orders[0][:3].tolist(), orders[1][:3].tolist()
    return {
        "spearman_rho": spearman_rho(attention.numpy(), shapley.numpy()),
        "top1_match": top_attention[0] == top_shapley[0],
        "top3_overlap": len(set(top_attention) & set(top_shapley)) / min(3, n),
        "deletion_auc_attn": _area(deletion[0]),
        "deletion_auc_shapley": _area(deletion[1]),
        "deletion_auc_random": _area(deletion[2:].mean(0)),
        "insertion_auc_attn": _area(insertion[0]),
        "insertion_auc_shapley": _area(insertion[1]),
        "insertion_auc_random": _area(insertion[2:].mean(0)),
        "deletion_curve_attn": deletion[0].tolist(),
        "insertion_curve_attn": insertion[0].tolist(),
    }


def regional_faithfulness(
    node_scores: Tensor,
    masks: dict[str, Tensor],
    shapley: dict[str, float],
    *,
    rule_out: bool = False,
) -> dict[str, Any]:
    """Attention ``mass`` (share of all scores) and ``lift`` (mass over node share) per region.

    Under ``rule_out`` attention is ranked against the negated Shapley values, so the strongest
    negative deletion effect comes first, while ``shapley`` keeps its sign.
    """
    scores = node_scores.detach().double().cpu()
    total = float(scores.sum())
    mass: dict[str, float] = {}
    lift: dict[str, float] = {}
    for region in REGION_ORDER:
        mask = masks[region].cpu()
        mass[region] = float(scores[mask].sum()) / total
        share = int(mask.sum()) / scores.numel()
        lift[region] = mass[region] / share if share > 0 else math.nan
    sign = -1.0 if rule_out else 1.0
    ranked = {region: sign * shapley[region] for region in REGION_ORDER}
    leaders = {
        "mass_leader": leader(mass),
        "lift_leader": leader(lift),
        "shapley_leader": leader(ranked),
    }
    target = np.array([ranked[r] for r in REGION_ORDER])
    lifts = np.array([lift[r] for r in REGION_ORDER])
    defined = np.isfinite(lifts)
    return {
        "mass": mass,
        "lift": lift,
        "shapley": {region: shapley[region] for region in REGION_ORDER},
        **{key: value or "" for key, value in leaders.items()},
        "mass_leader_agrees": leaders["mass_leader"] is not None
        and leaders["mass_leader"] == leaders["shapley_leader"],
        "lift_leader_agrees": leaders["lift_leader"] is not None
        and leaders["lift_leader"] == leaders["shapley_leader"],
        "spearman_rho_mass": spearman_rho(np.array([mass[r] for r in REGION_ORDER]), target),
        "spearman_rho_lift": spearman_rho(lifts[defined], target[defined]),
    }
