"""Lead Shapley values, interactions and attention faithfulness on games with known answers."""

from __future__ import annotations

import pytest
import torch

from lynx_ecg.explain.faithfulness import lead_faithfulness, regional_faithfulness, spearman_rho
from lynx_ecg.explain.lead_game import (
    CANONICAL_TERRITORIES,
    RBBB_TERRITORIES,
    exact_lead_shapley,
    lead_interactions,
    merged_game,
    pair_interactions,
    pair_interactions_by_size,
    sample_coalition_masks,
)

pytestmark = pytest.mark.unit


def game(n: int, value) -> torch.Tensor:
    """``[2^n, 1]`` coalition table of ``value(set of players)``."""
    rows = [[float(value({j for j in range(n) if code >> j & 1}))] for code in range(2**n)]
    return torch.tensor(rows, dtype=torch.float64)


def test_shapley_is_efficient_and_symmetric() -> None:
    result = exact_lead_shapley(game(4, lambda s: 2 * ({0, 1} <= s) + 3 * (3 in s) + 1))
    assert result["shapley"][:, 0].tolist() == pytest.approx([1, 1, 0, 3])
    assert result["efficiency_error"] < 1e-12
    assert result["alone"][:, 0].tolist() == [1, 1, 1, 4]
    assert result["leave_one_out"][:, 0].tolist() == [4, 4, 6, 3]


def test_interactions_sign_size_weights_and_merged_players() -> None:
    both, _ = pair_interactions(game(3, lambda s: {0, 1} <= s))
    either, _ = pair_interactions(game(3, lambda s: bool({0, 1} & s)))
    assert float(both[0, 1, 0]) == pytest.approx(1) and float(both[0, 2, 0]) == pytest.approx(0)
    assert float(either[0, 1, 0]) == pytest.approx(-1)
    triple = game(4, lambda s: {0, 1, 2} <= s)
    assert pair_interactions_by_size(triple)[:, 0, 1, 0].tolist() == pytest.approx([0, 0.5, 1])
    assert float(pair_interactions(triple)[0][0, 1, 0]) == pytest.approx(0.5)
    merged = merged_game(game(4, lambda s: {1, 3} <= s), [[0, 1], [2, 3]])
    assert merged[:, 0].tolist() == [0, 0, 0, 1]


def test_interactions_map_territories_to_present_leads_and_center_the_empty_game() -> None:
    present = torch.tensor([False, True, False, True, False, True, False, True])
    # The players are leads 1, 3, 5 and 7; 5 and 7 need each other, and no lead scores 5.
    values = game(4, lambda s: float({2, 3} <= s) if s else 5.0)
    territories = {"x": [0, 1], "y": [5, 6], "z": [2, 3], "w": [7], "none": [4]}
    out = lead_interactions(values, present, territories)
    centered = torch.tensor(out["pairs_centered_logit"], dtype=torch.float64)[..., 0]
    assert float(centered[5, 7]) == pytest.approx(1) and float(centered[1, 3]) == pytest.approx(0)
    assert torch.isnan(centered[0, 5])
    assert out["empty_baseline_shift_logit"] == pytest.approx([5 / 3])
    territory = torch.tensor(out["territories_logit"], dtype=torch.float64)[..., 0]
    assert torch.isnan(territory[4]).all() and torch.isfinite(territory[1, 3])
    assert "pairs_logit" not in lead_interactions(values, present, territories, include_pairs=False)
    for named in (CANONICAL_TERRITORIES, RBBB_TERRITORIES):
        assert sorted(lead for leads in named.values() for lead in leads) == list(range(12))


def test_sampled_coalitions_are_distinct_nonempty_subsets_of_present_leads() -> None:
    present = torch.tensor([True, False, True, True, False, True])
    masks = sample_coalition_masks(present, seed=4)
    assert masks.any(dim=1).all() and not (masks & ~present).any()
    assert len({tuple(row) for row in masks.tolist()}) == len(masks) >= 7
    assert torch.equal(masks, sample_coalition_masks(present, seed=4))
    assert sample_coalition_masks(torch.tensor([False, True])).tolist() == [[False, True]]


def test_attention_ranked_like_shapley_beats_the_inverted_ranking() -> None:
    weights = torch.tensor([4.0, 1.0, 3.0, 0.5, 2.0], dtype=torch.float64)
    values = game(5, lambda s: sum(float(weights[j]) for j in s))
    good = lead_faithfulness(values, weights, weights, target_class=0)
    bad = lead_faithfulness(values, -weights, weights, target_class=0)
    assert good["spearman_rho"] == 1 and good["top1_match"] and good["top3_overlap"] == 1
    assert good["deletion_auc_attn"] == good["deletion_auc_shapley"] < good["deletion_auc_random"]
    assert bad["deletion_auc_attn"] > bad["deletion_auc_random"]
    assert bad["insertion_auc_attn"] < bad["insertion_auc_random"]
    assert good["deletion_curve_attn"] == pytest.approx([10.5, 6.5, 3.5, 1.5, 0.5, 0])
    assert good["insertion_curve_attn"] == pytest.approx([0, 4, 7, 9, 10, 10.5])


def test_regional_mass_lift_leaders_and_rule_out() -> None:
    masks = {
        "pr": torch.tensor([True, False, False, False, False]),
        "qrs": torch.tensor([False, True, True, False, False]),
        "t": torch.zeros(5, dtype=torch.bool),
    }
    scores = torch.tensor([3.0, 2.0, 2.0, 2.0, 1.0])
    shapley = {"pr": 2.0, "qrs": 1.0, "t": -1.0}
    result = regional_faithfulness(scores, masks, shapley)
    assert result["mass"] == pytest.approx({"pr": 0.3, "qrs": 0.4, "t": 0})
    assert (result["mass_leader"], result["lift_leader"], result["shapley_leader"]) == (
        "qrs",
        "pr",
        "pr",
    )
    assert result["lift_leader_agrees"] and not result["mass_leader_agrees"]
    assert regional_faithfulness(scores, masks, shapley, rule_out=True)["shapley_leader"] == "t"
    a = torch.tensor([1.0, 1.0, 2.0]).numpy()
    assert spearman_rho(a, a) == pytest.approx(1)
    assert spearman_rho(a, a * 0) != spearman_rho(a, a * 0)
