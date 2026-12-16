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
    pairs_by_size = torch.tensor(out["pairs_logit_by_size"], dtype=torch.float64)[..., 0]
    assert pairs_by_size.shape == (3, 8, 8)
    assert pairs_by_size[:, 5, 7].tolist() == [1.0, 1.0, 1.0]
    assert torch.isnan(pairs_by_size[:, 0, 5]).all()
    terr_by_size = torch.tensor(out["territories_logit_by_size"], dtype=torch.float64)[..., 0]
    assert terr_by_size[:, 1, 3].tolist() == [1.0, 1.0, 1.0]
