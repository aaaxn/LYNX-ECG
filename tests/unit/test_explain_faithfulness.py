"""Attention faithfulness audits against exact lead and regional games."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

import explain.faithfulness as faithfulness
from explain.faithfulness import (
    evaluate_lead_faithfulness,
    evaluate_regional_faithfulness,
    normalized_auc,
    ranked_masks,
    spearman_rho,
)
from explain.lead_game import (
    coalition_logits,
    empty_coalition_logits,
    exact_lead_shapley,
    extract_attention_summary,
    lead_tokens,
)
from explain.region_intervention import RegionNodeMasks
from tests.fixtures.hier_graph import ring_subgraph_inputs, tiny_hier_model

pytestmark = pytest.mark.unit

NUM_LEADS = 6


@pytest.fixture
def additive_oracle(monkeypatch) -> torch.Tensor:
    """Lead game ``v(S) = sum of w_j over S`` for class 1; class 0 is constant."""
    weights = torch.tensor([5.0, 0.5, 3.0, 99.0, 1.0, 4.0], dtype=torch.float64)
    calls: list[torch.Tensor] = []

    def oracle(model, tokens, masks: torch.Tensor) -> torch.Tensor:
        calls.append(masks.clone())
        value = masks.double() @ weights
        return torch.stack([torch.zeros_like(value), value], dim=1)

    monkeypatch.setattr(faithfulness, "coalition_logits", oracle)
    weights.calls = calls  # type: ignore[attr-defined]
    return weights


PRESENT = torch.tensor([True, True, True, False, True, True])


def _audit(attention: torch.Tensor, shapley: torch.Tensor, **kw):
    return evaluate_lead_faithfulness(
        None, torch.zeros(NUM_LEADS, 4), PRESENT, attention, shapley, target_class=1, **kw
    )


def test_attention_matching_the_oracle_scores_like_shapley_and_beats_random(
    additive_oracle,
) -> None:
    shapley = additive_oracle.clone()
    result = _audit(additive_oracle.float(), shapley, n_random=64)
    assert result.spearman_rho == pytest.approx(1.0)
    assert result.top1_match and result.top3_overlap == 1.0
    assert result.deletion_auc_attn == pytest.approx(result.deletion_auc_shapley)
    assert result.insertion_auc_attn == pytest.approx(result.insertion_auc_shapley)
    assert result.deletion_auc_attn < result.deletion_auc_random
    assert result.insertion_auc_attn > result.insertion_auc_random
    deletion = np.array(result.deletion_curve_attn)
    insertion = np.array(result.insertion_curve_attn)
    total = float(additive_oracle[PRESENT].sum())
    assert deletion.tolist() == pytest.approx([total, 8.5, 4.5, 1.5, 0.5, 0.0])
    assert insertion.tolist() == pytest.approx([0.0, 5.0, 9.0, 12.0, 13.0, 13.5])
    assert (np.diff(deletion) <= 0).all() and (np.diff(insertion) >= 0).all()
    assert all(not bool(m[:, 3].any()) for m in additive_oracle.calls)  # type: ignore[attr-defined]


def test_inverted_attention_is_worse_than_random_on_both_curves(additive_oracle) -> None:
    inverted = -additive_oracle.float()
    good = _audit(additive_oracle.float(), additive_oracle.clone(), n_random=64)
    bad = _audit(inverted, additive_oracle.clone(), n_random=64)
    assert bad.spearman_rho == pytest.approx(-1.0)
    assert not bad.top1_match and bad.top3_overlap == pytest.approx(1 / 3)
    assert good.deletion_auc_attn < bad.deletion_auc_random < bad.deletion_auc_attn
    assert good.insertion_auc_attn > bad.insertion_auc_random > bad.insertion_auc_attn
    assert bad.deletion_auc_random == pytest.approx(good.deletion_auc_random)
    total = float(additive_oracle[PRESENT].sum())
    assert bad.deletion_auc_attn + bad.insertion_auc_attn == pytest.approx(total)


def test_random_baseline_of_an_additive_game_is_the_straight_line(additive_oracle) -> None:
    result = _audit(additive_oracle.float(), additive_oracle.clone(), n_random=4000, seed=3)
    total = float(additive_oracle[PRESENT].sum())
    assert result.deletion_auc_random == pytest.approx(total / 2, rel=0.02)
    assert result.insertion_auc_random == pytest.approx(total / 2, rel=0.02)


def test_auc_is_normalized_by_curve_length() -> None:
    assert normalized_auc(torch.tensor([1.0, 0.0, 0.0])) == pytest.approx(0.25)
    assert normalized_auc(torch.tensor([0.0, 1.0, 1.0])) == pytest.approx(0.75)
    assert normalized_auc(torch.ones(13)) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        normalized_auc(torch.ones(1))


def test_ranked_masks_delete_and_insert_in_rank_order() -> None:
    players = torch.tensor([1, 4, 5])
    deletion, insertion = ranked_masks(players, torch.tensor([2, 0, 1]), num_leads=6)
    assert deletion.int().tolist() == [
        [0, 1, 0, 0, 1, 1],
        [0, 1, 0, 0, 1, 0],
        [0, 0, 0, 0, 1, 0],
        [0, 0, 0, 0, 0, 0],
    ]
    assert torch.equal(insertion, deletion[0] & ~deletion)


def test_top3_overlap_and_ties_follow_lead_index(additive_oracle) -> None:
    flat = torch.zeros(NUM_LEADS)
    result = _audit(flat, additive_oracle.clone())
    assert math.isnan(result.spearman_rho)
    assert result.top1_match and result.top3_overlap == pytest.approx(2 / 3)


def test_single_present_lead_and_input_validation(monkeypatch) -> None:
    monkeypatch.setattr(
        faithfulness, "coalition_logits", lambda m, t, masks: masks.double()[:, :2] * 2.0
    )
    present = torch.tensor([False, True, False])
    result = evaluate_lead_faithfulness(
        None, torch.zeros(3, 4), present, torch.ones(3), torch.ones(3), target_class=1
    )
    assert result.deletion_curve_attn == [2.0, 0.0]
    assert result.insertion_curve_attn == [0.0, 2.0]
    assert result.top1_match and result.top3_overlap == 1.0 and math.isnan(result.spearman_rho)
    with pytest.raises(ValueError, match=r"\[L\]"):
        evaluate_lead_faithfulness(
            None, torch.zeros(3, 4), present, torch.ones(2), torch.ones(3), target_class=0
        )
    with pytest.raises(ValueError, match="finite"):
        evaluate_lead_faithfulness(
            None,
            torch.zeros(3, 4),
            present,
            torch.tensor([0.0, math.nan, 0.0]),
            torch.ones(3),
            target_class=0,
        )


def test_lead_audit_on_a_real_model_uses_the_exact_lead_game() -> None:
    torch.manual_seed(0)
    model = tiny_hier_model(num_leads=NUM_LEADS).eval()
    inputs = ring_subgraph_inputs(num_subgraphs=10, k_nodes=5)
    inputs.update(
        subgraph_lead=torch.tensor([0, 0, 1, 1, 2, 2, 4, 4, 5, 5]),
        subgraph_exam=torch.zeros(10, dtype=torch.long),
        batch_size=1,
        beat_rpeak_t=torch.tensor([0.0, 0.8] * 5),
    )
    tokens, present, logits = lead_tokens(model, inputs)
    attention = extract_attention_summary(model, inputs).inter_lead_per_class[2]
    shapley = torch.tensor(exact_lead_shapley(model, tokens[0], present[0])["shapley_logit"])[:, 2]
    result = evaluate_lead_faithfulness(
        model, tokens, present, attention, shapley, target_class=2, n_random=8
    )
    full, empty = float(logits[0, 2]), float(empty_coalition_logits(model)[2])
    assert result.deletion_curve_attn[0] == pytest.approx(full, abs=1e-5)
    assert result.deletion_curve_attn[-1] == pytest.approx(empty, abs=1e-6)
    assert result.insertion_curve_attn[0] == pytest.approx(empty, abs=1e-6)
    assert result.insertion_curve_attn[-1] == pytest.approx(full, abs=1e-5)
    assert len(result.deletion_curve_attn) == 6
    assert -1.0 <= result.spearman_rho <= 1.0
    first = int(attention.masked_fill(~present[0], -1.0).argmax())
    keep = present.clone()
    keep[0, first] = False
    expected = float(coalition_logits(model, tokens[0], keep)[0, 2])
    assert result.deletion_curve_attn[1] == pytest.approx(expected, abs=1e-6)


def _region_masks() -> RegionNodeMasks:
    idx = torch.arange(10)
    return RegionNodeMasks(pr=idx < 2, qrs=(idx >= 2) & (idx < 6), t=(idx >= 6) & (idx < 9))


def test_regional_mass_lift_and_leaders() -> None:
    scores = torch.tensor([0.1, 0.1, 0.3, 0.3, 0.3, 0.3, 0.05, 0.05, 0.05, 0.25])
    result = evaluate_regional_faithfulness(
        scores, _region_masks(), {"pr": 0.2, "qrs": 1.5, "t": -0.3}
    )
    total = float(scores.sum())
    assert result.mass == pytest.approx({"pr": 0.2 / total, "qrs": 1.2 / total, "t": 0.15 / total})
    assert result.lift["qrs"] == pytest.approx((1.2 / total) / 0.4)
    assert result.lift["pr"] == pytest.approx((0.2 / total) / 0.2)
    assert result.mass_leader == result.lift_leader == result.shapley_leader == "qrs"
    assert result.mass_leader_agrees and result.lift_leader_agrees
    assert result.spearman_rho_mass == pytest.approx(1.0)
    assert result.spearman_rho_lift == pytest.approx(1.0)


def test_regional_disagreement_and_empty_region() -> None:
    idx = torch.arange(6)
    masks = RegionNodeMasks(pr=idx < 3, qrs=(idx >= 3) & (idx < 5), t=torch.zeros(6, dtype=bool))
    scores = torch.tensor([0.4, 0.4, 0.4, 0.1, 0.1, 0.0])
    result = evaluate_regional_faithfulness(scores, masks, {"pr": -1.0, "qrs": 2.0, "t": 0.5})
    assert result.mass_leader == "pr" and result.shapley_leader == "qrs"
    assert not result.mass_leader_agrees
    assert math.isnan(result.lift["t"])
    assert result.lift_leader == "pr" and not result.lift_leader_agrees
    assert result.spearman_rho_mass == pytest.approx(-0.5)
    assert result.spearman_rho_lift == pytest.approx(-1.0)


def test_regional_audit_validates_inputs() -> None:
    masks = _region_masks()
    shap = {"pr": 0.0, "qrs": 1.0, "t": 0.0}
    with pytest.raises(ValueError, match="non-negative"):
        evaluate_regional_faithfulness(-torch.ones(10), masks, shap)
    with pytest.raises(ValueError, match=r"\[N\]"):
        evaluate_regional_faithfulness(torch.ones(9), masks, shap)
    with pytest.raises(ValueError, match="misses"):
        evaluate_regional_faithfulness(torch.ones(10), masks, {"pr": 0.0})


def test_spearman_handles_ties_and_constants() -> None:
    assert spearman_rho(np.array([1.0, 2.0, 3.0]), np.array([10.0, 20.0, 30.0])) == 1.0
    assert spearman_rho(np.array([1.0, 1.0, 2.0]), np.array([0.0, 0.0, 5.0])) == pytest.approx(1.0)
    assert math.isnan(spearman_rho(np.ones(3), np.arange(3.0)))
    assert math.isnan(spearman_rho(np.ones(1), np.ones(1)))
