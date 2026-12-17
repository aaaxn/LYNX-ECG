"""The pair interaction index of the lead game."""

from __future__ import annotations

import pytest
import torch

import explain.lead_game as lead_game
from explain.lead_game import merged_game, pair_interactions, pair_interactions_by_size

pytestmark = pytest.mark.unit


def game(n: int, value) -> torch.Tensor:
    """``[2^n, 1]`` values of ``value(set of players)``."""
    rows = [[float(value({j for j in range(n) if code >> j & 1}))] for code in range(2**n)]
    return torch.tensor(rows, dtype=torch.float64)


def test_pairs_that_need_each_other_interact_positively_and_substitutes_negatively() -> None:
    both = pair_interactions(game(3, lambda s: {0, 1} <= s))
    either = pair_interactions(game(3, lambda s: bool({0, 1} & s)))
    additive = pair_interactions(game(3, lambda s: sum(j + 1 for j in s)))
    assert float(both[0, 1, 0]) == pytest.approx(1.0)
    assert float(both[0, 2, 0]) == pytest.approx(0.0)
    assert float(either[0, 1, 0]) == pytest.approx(-1.0)
    assert torch.allclose(additive[0, 1:], torch.zeros(2, 1, dtype=torch.float64))
    assert torch.isnan(both[1, 1, 0])
    assert torch.equal(both[1, 0], both[0, 1])


def test_pair_interaction_weights_the_subsets_by_size() -> None:
    triple = pair_interactions(game(4, lambda s: {0, 1, 2} <= s))
    assert float(triple[0, 1, 0]) == pytest.approx(1 / 6 + 2 / 6)
    assert float(triple[0, 3, 0]) == pytest.approx(0.0)


def test_merged_game_treats_each_group_as_one_player() -> None:
    values = game(4, lambda s: {1, 3} <= s)
    merged = merged_game(values, [[0, 1], [2, 3]])
    assert merged[:, 0].tolist() == [0.0, 0.0, 0.0, 1.0]
    assert float(pair_interactions(merged)[0, 1, 0]) == pytest.approx(1.0)


def test_pair_interaction_by_size_holds_each_size_and_averages_to_the_index() -> None:
    values = game(4, lambda s: {0, 1, 2} <= s)
    by_size = pair_interactions_by_size(values)
    assert by_size.shape == (3, 4, 4, 1)
    assert by_size[:, 0, 1, 0].tolist() == pytest.approx([0.0, 0.5, 1.0])
    torch.testing.assert_close(by_size.mean(0), pair_interactions(values), equal_nan=True)


def test_lead_interactions_map_territories_to_the_present_leads(monkeypatch) -> None:
    present = torch.tensor([False, True, False, True, False, True, False, True])

    def unanimity_of_leads_5_and_7(model, tokens, masks: torch.Tensor) -> torch.Tensor:
        return (masks[:, 5] & masks[:, 7]).double().unsqueeze(1)

    monkeypatch.setattr(lead_game, "coalition_logits", unanimity_of_leads_5_and_7)
    territories = {"x": [0, 1], "y": [5, 6], "z": [2, 3], "w": [7], "none": [4]}
    out = lead_game.lead_interactions(None, torch.zeros(8, 4), present, territories)
    terr = torch.tensor(out["territories_logit"], dtype=torch.float64)[..., 0]
    assert float(terr[1, 3]) == pytest.approx(1.0)
    assert float(terr[0, 1]) == pytest.approx(0.0) and float(terr[2, 3]) == pytest.approx(0.0)
    assert torch.isnan(terr[4]).all()
    pairs = torch.tensor(out["pairs_logit"], dtype=torch.float64)[..., 0]
    assert pairs.shape == (8, 8)
    assert float(pairs[5, 7]) == pytest.approx(1.0)
    assert torch.isnan(pairs[0, 5])


def test_canonical_territories_name_the_standard_twelve_leads() -> None:
    from explain.ecg_taxonomy import TWELVE_LEAD_DISPLAY_NAMES as NAMES

    assert lead_game.CANONICAL_TERRITORIES == {
        "inferior": [1, 2, 5],
        "lateral": [0, 4, 10, 11],
        "septal_anterior": [6, 7, 8, 9],
        "avr": [3],
    }
    named = {k: [NAMES[i] for i in v] for k, v in lead_game.CANONICAL_TERRITORIES.items()}
    assert named == {
        "inferior": ["II", "III", "aVF"],
        "lateral": ["I", "aVL", "V5", "V6"],
        "septal_anterior": ["V1", "V2", "V3", "V4"],
        "avr": ["aVR"],
    }
    assert lead_game.RBBB_TERRITORIES == {
        "precordial_right": [6, 7],
        "lateral_s": [0, 11],
        "other": [1, 2, 3, 4, 5, 8, 9, 10],
    }
    for territories in (lead_game.CANONICAL_TERRITORIES, lead_game.RBBB_TERRITORIES):
        leads = sorted(lead for members in territories.values() for lead in members)
        assert leads == list(range(12)), "territories must partition the 12 leads"


def test_centering_removes_the_arbitrary_empty_coalition_from_every_pair() -> None:
    n = 4
    additive_with_offset_empty = game(n, lambda s: sum(j + 1 for j in s) if s else 5.0)
    raw = pair_interactions(additive_with_offset_empty)
    shift = lead_game.empty_baseline_shift(additive_with_offset_empty)
    centered = lead_game.centered_pair_interactions(additive_with_offset_empty)
    off_diag = ~torch.eye(n, dtype=torch.bool)
    assert float(shift[0]) == pytest.approx(5.0 / (n - 1))
    assert torch.allclose(raw[off_diag], torch.full((n * (n - 1), 1), 5.0 / 3, dtype=torch.float64))
    assert torch.allclose(centered[off_diag], torch.zeros(n * (n - 1), 1, dtype=torch.float64))
    assert torch.isnan(centered.diagonal()).all()
    both = game(3, lambda s: {0, 1} <= s)
    torch.testing.assert_close(
        lead_game.centered_pair_interactions(both), pair_interactions(both), equal_nan=True
    )


def test_lead_interactions_report_raw_and_centered_contrasts(monkeypatch) -> None:
    present = torch.tensor([True, True, True, False])

    def offset_additive(model, tokens, masks: torch.Tensor) -> torch.Tensor:
        values = masks.double() @ torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float64)
        values[~masks.any(dim=1)] = 6.0
        return values.unsqueeze(1)

    monkeypatch.setattr(lead_game, "coalition_logits", offset_additive)
    terr = {"a": [0], "b": [1, 2], "none": [3]}
    out = lead_game.lead_interactions(None, torch.zeros(4, 2), present, terr)
    shift = torch.tensor(out["empty_baseline_shift_logit"])
    assert float(shift[0]) == pytest.approx(6.0 / 2)
    pairs = torch.tensor(out["pairs_logit"])[..., 0]
    centered = torch.tensor(out["pairs_centered_logit"])[..., 0]
    assert float(pairs[0, 1]) == pytest.approx(3.0)
    assert float(centered[0, 1]) == pytest.approx(0.0)
    assert torch.isnan(centered[3]).all()
    terr_raw = torch.tensor(out["territories_logit"])[..., 0]
    terr_centered = torch.tensor(out["territories_centered_logit"])[..., 0]
    assert float(out["territory_empty_baseline_shift_logit"][0]) == pytest.approx(6.0)
    assert float(terr_raw[0, 1]) == pytest.approx(6.0)
    assert float(terr_centered[0, 1]) == pytest.approx(0.0)
    assert "pairs_centered_prob" in out and "territories_centered_prob" in out


def test_sample_coalition_masks_are_distinct_nonempty_subsets_of_present() -> None:
    present = torch.zeros(12, dtype=torch.bool)
    present[[0, 2, 3, 5, 7, 8, 11]] = True
    masks = lead_game.sample_coalition_masks(present, n_singletons=3, n_pairs=4, n_random=4)
    assert masks.dtype == torch.bool and masks.shape[1] == 12
    assert not (masks & ~present).any()
    sizes = masks.sum(1)
    assert bool((sizes >= 1).all()) and bool((sizes < 7).all())
    assert int((sizes == 1).sum()) >= 3 and int((sizes == 2).sum()) >= 4
    assert torch.unique(masks, dim=0).shape[0] == masks.shape[0]
    again = lead_game.sample_coalition_masks(present.unsqueeze(0))
    assert torch.equal(masks, again)
    other = lead_game.sample_coalition_masks(present, seed=1)
    assert not torch.equal(masks, other)


def test_sample_coalition_masks_with_one_or_no_present_lead() -> None:
    one = torch.tensor([False, True, False])
    assert lead_game.sample_coalition_masks(one).tolist() == [[False, True, False]]
    with pytest.raises(ValueError, match="no leads"):
        lead_game.sample_coalition_masks(torch.zeros(3, dtype=torch.bool))
    with pytest.raises(ValueError, match="bool"):
        lead_game.sample_coalition_masks(torch.ones(3))


def _four_lead_model_and_inputs(*, shared_rpeaks: bool = False):
    from tests.fixtures.hier_graph import ring_subgraph_inputs, tiny_hier_model

    torch.manual_seed(0)
    model = tiny_hier_model(num_leads=4).eval()
    inputs = ring_subgraph_inputs(num_subgraphs=6, k_nodes=6)
    inputs.update(
        subgraph_lead=torch.tensor([0, 0, 1, 1, 3, 3]),
        subgraph_exam=torch.zeros(6, dtype=torch.long),
        batch_size=1,
    )
    per_lead = [0.0, 0.8, 0.1, 0.9, 0.05, 0.85]
    inputs["beat_rpeak_t"] = torch.tensor([0.0, 0.8] * 3 if shared_rpeaks else per_lead)
    return model, inputs


def test_return_attention_keeps_logits_and_state_dict() -> None:
    model, inputs = _four_lead_model_and_inputs()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    plain = model(**inputs).logits
    out = model(**inputs, return_attention=True)
    torch.testing.assert_close(out.logits, plain, atol=1e-5, rtol=0)
    after = model.state_dict()
    assert list(after) == list(before)
    assert all(torch.equal(after[k], before[k]) for k in before)
    assert not any(".lead_attn" in k or "regional_gate" in k for k in after)
    attn = out.attention
    assert attn is not None and attn.regional_gate is not None and attn.lead_self_attn is not None
    assert len(attn.lead_self_attn) == len(model.axial.lead_layers)
    assert attn.lead_self_attn[0].shape == (1, 2, 4, 4)


def test_explicit_attention_matches_sdpa_and_rows_are_distributions() -> None:
    from models.axial import PreNormLayer

    torch.manual_seed(1)
    layer = PreNormLayer(16, num_heads=2, dropout=0.1).eval()
    x = torch.randn(3, 5, 16)
    present = torch.tensor([[1, 1, 0, 1, 0], [1, 1, 1, 1, 1], [0, 1, 0, 0, 0]], dtype=torch.bool)
    mask = torch.zeros(3, 1, 1, 5).masked_fill(~present[:, None, None, :], float("-inf"))
    plain = layer(x, mask)
    out, weights = layer(x, mask, return_attention=True)
    torch.testing.assert_close(out, plain, atol=1e-5, rtol=0)
    assert weights.shape == (3, 2, 5, 5) and weights.dtype == torch.float32
    torch.testing.assert_close(weights.sum(-1), torch.ones(3, 2, 5))
    assert bool((weights * ~present[:, None, None, :] == 0).all())


def test_attention_summary_surfaces_lead_self_attention_and_regional_gate() -> None:
    model, inputs = _four_lead_model_and_inputs()
    summary = lead_game.extract_attention_summary(model, inputs)
    assert summary.lead_self_attn is not None and summary.regional_gate is not None
    assert summary.lead_self_attn.shape == (4, 4)
    present = summary.lead_present
    assert present.tolist() == [True, True, False, True]
    rows = summary.lead_self_attn[present]
    torch.testing.assert_close(rows.sum(-1), torch.ones(3))
    assert bool((rows[:, ~present] == 0).all())
    gate = summary.regional_gate
    assert gate.shape == (inputs["x"].shape[0],)
    per_beat = torch.zeros(6).index_add_(0, inputs["subgraph_node_batch"], gate)
    torch.testing.assert_close(per_beat, torch.ones(6))


def test_attention_summary_without_lead_layers_has_no_lead_self_attention() -> None:
    from models.hier_model import LynxECGModel
    from tests.fixtures.hier_graph import single_exam_ring_inputs

    model = LynxECGModel(
        num_classes=3, num_leads=2, hidden_channels=16, beat_encoder_layers=1,
        beat_encoder_mlp_hidden=32, beat_encoder_heads=2, axial_heads=2, axial_lead_layers=0,
    )  # fmt: skip
    summary = lead_game.extract_attention_summary(model, single_exam_ring_inputs())
    assert summary.lead_self_attn is None and summary.regional_gate is not None


def test_check_lead_factorization_on_sampled_coalitions() -> None:
    model, inputs = _four_lead_model_and_inputs(shared_rpeaks=True)
    assert lead_game.check_lead_factorization(model, inputs) < 1e-5


def test_cached_lead_game_freezes_the_exam_rhythm_context() -> None:
    model, inputs = _four_lead_model_and_inputs()
    assert lead_game.check_lead_factorization(model, inputs) > 1e-6
    with torch.no_grad():
        model.axial.global_rhythm_scale.zero_()
    assert lead_game.check_lead_factorization(model, inputs) < 1e-5
