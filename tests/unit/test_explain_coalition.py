"""The regional deletion game on known games."""

from __future__ import annotations

import pytest
import torch

from lynx_ecg.explain.coalition import (
    STATES,
    exact_regional_shapley,
    factorial_effects,
    prepare_deletions,
    score_deletions,
    shapley_entry,
)
from lynx_ecg.explain.regions import region_lift, region_masks
from lynx_ecg.explain.timeline import exam_inputs
from lynx_ecg.model.lynx import ModelOutput
from tests.unit.test_explain_occlusion import _exam

pytestmark = pytest.mark.unit


def _values(value) -> dict[str, float]:
    return {state: float(value(set(state.split("+")) - {"intact"})) for state in STATES}


def test_shapley_is_efficient_and_symmetric() -> None:
    additive = exact_regional_shapley(
        _values(lambda gone: 10 - 2 * ("pr" in gone) - 3 * ("qrs" in gone) - ("t" in gone))
    )
    assert additive["contributions_logit"] == pytest.approx({"pr": 2, "qrs": 3, "t": 1})
    assert additive["joint_drop_logit"] == 6 and additive["efficiency_error"] == pytest.approx(0)
    redundant = exact_regional_shapley(_values(lambda gone: 0 if {"pr", "qrs"} <= gone else 1))
    assert redundant["contributions_logit"] == pytest.approx({"pr": 0.5, "qrs": 0.5, "t": 0})
    assert redundant["pair_interactions_logit"]["pr+qrs"] == pytest.approx(1)


def test_factorial_effects_agree_with_shapley() -> None:
    values = dict(zip(STATES, (1.0, 0.7, 0.6, 0.9, 0.2, 0.65, 0.5, 0.1), strict=True))
    effects = factorial_effects(values)["factorial_effects"]
    shapley = exact_regional_shapley(values)
    assert shapley["pair_interactions_logit"] == pytest.approx(
        {p: -2 * effects[p.replace("+", "*")] for p in ("pr+qrs", "pr+t", "qrs+t")}
    )
    assert shapley["contributions_logit"] == pytest.approx(
        {r: effects[r] + effects["pr*qrs*t"] / 3 for r in ("pr", "qrs", "t")}
    )


class _SumModel:
    def __call__(self, **inputs) -> ModelOutput:
        total = inputs["x"][:, 0].sum()
        return ModelOutput(logits=torch.stack([total, -total]).reshape(1, 2))


def test_eight_states_score_the_exam_with_the_regions_removed() -> None:
    timeline, coords = _exam()
    inputs = exam_inputs(timeline)
    masks = region_masks(inputs["node_rpeak_t"])
    scored = score_deletions(
        _SumModel(), prepare_deletions(inputs, masks, timeline, coords), (0, 1)
    )
    assert tuple(scored[0]) == STATES
    removed = masks["pr"] | masks["t"]
    state = scored[0]["pr+t"]
    assert state["removed_nodes"] == int(removed.sum()) and state["failure"] is None
    assert state["logit"] == pytest.approx(float(inputs["x"][~removed, 0].sum()))
    assert state["empty_window_fractions"]["[0.12,0.45)"] >= 0
    entry, negated = shapley_entry(scored[0]), shapley_entry(scored[1])
    assert negated["joint_drop_logit"] == pytest.approx(-entry["joint_drop_logit"])

    everything = {r: torch.ones_like(m) if r == "pr" else m & False for r, m in masks.items()}
    empty = score_deletions(
        _SumModel(), prepare_deletions(inputs, everything, timeline, coords), [0]
    )
    assert empty[0]["pr"]["failure"] == "empty_exam"
    assert "undefined: empty_exam" in shapley_entry(empty[0])["error"]


def test_windows_are_half_open_and_lift_is_share_over_share() -> None:
    masks = region_masks(torch.tensor([-0.35, -0.07, -0.06, 0.12, 0.15, 0.45]))
    assert [m.nonzero().flatten().tolist() for m in masks.values()] == [[0], [2], [4]]
    importance = torch.tensor([1.0, -3.0, 0.0, 0.0])
    mask = torch.tensor([False, True, False, False])
    assert region_lift(importance, mask) == pytest.approx(3.0)
    assert region_lift(importance, mask & False) != region_lift(importance, mask & False)
