from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from explain.coalition import (
    EIGHT_STATE_ORDER,
    REGION_ORDER,
    SINGLE_PAIR_STATE_ORDER,
    evaluate_eight_state_coalitions,
    evaluate_eight_state_coalitions_multiclass,
    exact_regional_shapley,
    factorial_effects,
)
from explain.region_intervention import RegionNodeMasks
from models.hier_model import ModelOutput
from tests.fixtures.hier_graph import with_beat_timing

pytestmark = pytest.mark.unit


class _SumNodeModel(nn.Module):
    num_classes = 1

    def forward(self, **inputs) -> ModelOutput:
        return ModelOutput(logits=inputs["x"][:, 0].sum().reshape(1, 1))


class _ThreeClassSumModel(nn.Module):
    num_classes = 3

    def forward(self, **inputs) -> ModelOutput:
        r = inputs["x"][:, 0].sum()
        return ModelOutput(logits=torch.stack([r, 2.0 * r, -r]).reshape(1, 3))


def _analytic_inputs() -> dict:
    return with_beat_timing(
        {
            "x": torch.tensor([[0.25, 0.0], [0.50, 0.3], [1.00, 0.6], [-0.25, 1.0]]),
            "edge_index": torch.tensor([[0, 1, 2], [1, 2, 3]]),
            "edge_attr": torch.zeros((3, 2)),
            "subgraph_node_batch": torch.zeros(4, dtype=torch.long),
            "subgraph_lead": torch.zeros(1, dtype=torch.long),
            "subgraph_exam": torch.zeros(1, dtype=torch.long),
            "batch_size": 1,
        }
    )


def test_exact_regional_shapley_and_factorial_identities() -> None:
    additive = {
        "intact": 10.0,
        "pr": 8.0,
        "qrs": 7.0,
        "t": 9.0,
        "pr+qrs": 5.0,
        "pr+t": 7.0,
        "qrs+t": 6.0,
        "pr+qrs+t": 4.0,
    }
    res = exact_regional_shapley(additive)
    assert (*SINGLE_PAIR_STATE_ORDER, "pr+qrs+t") == EIGHT_STATE_ORDER
    assert res.contributions == pytest.approx({"pr": 2.0, "qrs": 3.0, "t": 1.0})
    assert res.joint_drop == pytest.approx(6.0) and res.efficiency_error == pytest.approx(0.0)

    redundant = {
        "intact": 1.0,
        "pr": 1.0,
        "qrs": 1.0,
        "t": 1.0,
        "pr+qrs": 0.0,
        "pr+t": 1.0,
        "qrs+t": 1.0,
        "pr+qrs+t": 0.0,
    }
    r_red = exact_regional_shapley(redundant)
    assert r_red.contributions == pytest.approx({"pr": 0.5, "qrs": 0.5, "t": 0.0})
    assert r_red.pair_interactions["pr+qrs"] == pytest.approx(1.0)

    vals = {
        "intact": 1.0,
        "pr": 0.7,
        "qrs": 0.6,
        "t": 0.9,
        "pr+qrs": 0.2,
        "pr+t": 0.65,
        "qrs+t": 0.5,
        "pr+qrs+t": 0.1,
    }
    fac, shap = factorial_effects(vals), exact_regional_shapley(vals)
    assert shap.pair_interactions == pytest.approx(
        {p: -2.0 * fac.effects[p.replace("+", "*")] for p in ("pr+qrs", "pr+t", "qrs+t")}
    )
    assert shap.contributions == pytest.approx(
        {r: fac.effects[r] + fac.effects["pr*qrs*t"] / 3.0 for r in REGION_ORDER}
    )


def test_eight_state_evaluation_cascade_empty_exam_and_multiclass() -> None:
    masks = RegionNodeMasks(
        pr=torch.tensor([False, True, False, False]),
        qrs=torch.tensor([False, False, True, False]),
        t=torch.tensor([False, False, False, True]),
    )
    ev = evaluate_eight_state_coalitions(_SumNodeModel(), _analytic_inputs(), masks, target_class=0)
    assert tuple(s.state for s in ev.states) == EIGHT_STATE_ORDER
    assert ev.states[-1].score is not None and ev.states[-1].score.logit == pytest.approx(0.25)
    assert exact_regional_shapley(ev.score_values("logit")).contributions == pytest.approx(
        {"pr": 0.5, "qrs": 1.0, "t": -0.25}
    )

    shared = evaluate_eight_state_coalitions_multiclass(
        _ThreeClassSumModel(), _analytic_inputs(), masks, target_classes=(0, 1, 2)
    )
    base = exact_regional_shapley(shared[0].score_values("logit"))
    doubled = exact_regional_shapley(shared[1].score_values("logit"))
    negated = exact_regional_shapley(shared[2].score_values("logit"))
    for region in REGION_ORDER:
        assert doubled.contributions[region] == pytest.approx(2.0 * base.contributions[region])
        assert negated.contributions[region] == pytest.approx(-base.contributions[region])

    inp = _analytic_inputs()
    inp["subgraph_node_batch"] = torch.tensor([0, 0, 0, 1])
    inp["subgraph_lead"] = torch.tensor([0, 1])
    inp["subgraph_exam"] = torch.tensor([0, 0])
    inp = with_beat_timing(inp)
    m_casc = RegionNodeMasks(
        pr=torch.tensor([True, False, False, False]),
        qrs=torch.tensor([False, True, False, False]),
        t=torch.tensor([False, False, True, False]),
    )
    ev_c = evaluate_eight_state_coalitions(_SumNodeModel(), inp, m_casc, target_class=0)
    assert ev_c.states[-1].removed_subgraphs == 1 and ev_c.states[-1].failure is None

    inp_e = _analytic_inputs()
    inp_e["x"], inp_e["edge_index"], inp_e["edge_attr"] = (
        inp_e["x"][:3],
        inp_e["edge_index"][:, :2],
        inp_e["edge_attr"][:2],
    )
    inp_e["subgraph_node_batch"] = torch.zeros(3, dtype=torch.long)
    inp_e = with_beat_timing(inp_e)
    m_empty = RegionNodeMasks(
        pr=torch.tensor([True, False, False]),
        qrs=torch.tensor([False, True, False]),
        t=torch.tensor([False, False, True]),
    )
    ev_e = evaluate_eight_state_coalitions(_SumNodeModel(), inp_e, m_empty, target_class=0)
    assert ev_e.states[-1].failure == "empty_exam"
    with pytest.raises(ValueError, match="empty_exam"):
        ev_e.score_values("logit")


class _EdgeCountModel(nn.Module):
    num_classes = 1

    def forward(self, **inputs) -> ModelOutput:
        return ModelOutput(logits=torch.tensor([[float(inputs["edge_index"].shape[1])]]))


class _SecondColumnModel(nn.Module):
    num_classes = 1

    def forward(self, **inputs) -> ModelOutput:
        return ModelOutput(logits=inputs["x"][:, 1].sum().reshape(1, 1))


def _chain_inputs() -> dict:
    """One beat of six nodes on a visibility-rich zig-zag, chain edges stored."""
    t = torch.tensor([-0.3, -0.2, -0.05, 0.0, 0.2, 0.3])
    y = torch.tensor([0.0, 1.0, 0.2, 2.0, 0.1, 0.5])
    edge_index = torch.tensor([[0, 1, 2, 3, 4], [1, 2, 3, 4, 5]])
    src, dst = edge_index
    dt = torch.zeros(6)
    dt[:-1] = t[1:] - t[:-1]
    inputs = with_beat_timing(
        {
            "x": torch.stack([y, dt], dim=1),
            "edge_index": edge_index,
            "edge_attr": torch.stack([t[dst] - t[src], y[dst] - y[src]], dim=1),
            "subgraph_node_batch": torch.zeros(6, dtype=torch.long),
            "subgraph_lead": torch.zeros(1, dtype=torch.long),
            "subgraph_exam": torch.zeros(1, dtype=torch.long),
            "batch_size": 1,
        }
    )
    inputs["node_rpeak_t"] = t
    return inputs


def _chain_masks() -> RegionNodeMasks:
    return RegionNodeMasks(
        pr=torch.tensor([False, True, False, False, False, False]),
        qrs=torch.tensor([False, False, True, False, False, False]),
        t=torch.tensor([False, False, False, False, True, False]),
    )


def test_wrapper_forwards_rebuild_visibility() -> None:
    inputs, masks = _chain_inputs(), _chain_masks()
    rebuilt = evaluate_eight_state_coalitions(_EdgeCountModel(), inputs, masks, target_class=0)
    induced = evaluate_eight_state_coalitions(
        _EdgeCountModel(), inputs, masks, target_class=0, rebuild_visibility=False
    )
    rebuilt_n = rebuilt.score_values("logit")
    induced_n = induced.score_values("logit")
    assert induced_n["intact"] == 5.0
    assert induced_n["pr"] == 3.0 and induced_n["pr+qrs"] == 2.0 and induced_n["pr+qrs+t"] == 0.0
    assert all(rebuilt_n[s] >= induced_n[s] for s in EIGHT_STATE_ORDER)
    assert rebuilt_n["pr+qrs+t"] >= 2.0


def test_wrapper_forwards_node_feature_names_for_dt_refresh() -> None:
    inputs, masks = _chain_inputs(), _chain_masks()
    plain = evaluate_eight_state_coalitions(_SecondColumnModel(), inputs, masks, target_class=0)
    refreshed = evaluate_eight_state_coalitions(
        _SecondColumnModel(),
        inputs,
        masks,
        target_class=0,
        node_feature_names=("amplitude", "dt_consecutive"),
    )
    total_dt = float(inputs["x"][:, 1].sum())
    for state in ("pr", "qrs", "t", "pr+qrs"):
        assert refreshed.score_values("logit")[state] == pytest.approx(total_dt)
        assert plain.score_values("logit")[state] < total_dt


def test_coalition_states_record_empty_readout_window_fractions() -> None:
    inputs, masks = _chain_inputs(), _chain_masks()
    ev = evaluate_eight_state_coalitions(_SumNodeModel(), inputs, masks, target_class=0)
    by_state = {s.state: s for s in ev.states}
    intact = by_state["intact"].empty_window_fractions
    assert intact is not None and set(intact) == {
        "[-0.55,-0.22)",
        "[-0.22,-0.06)",
        "[-0.06,0.12)",
        "[0.12,0.45)",
    }
    assert intact["[-0.22,-0.06)"] == 0.0
    after_pr = by_state["pr+qrs"].empty_window_fractions
    assert after_pr is not None and after_pr["[-0.22,-0.06)"] == 1.0

    inp_e = _analytic_inputs()
    inp_e["x"], inp_e["edge_index"], inp_e["edge_attr"] = (
        inp_e["x"][:3],
        inp_e["edge_index"][:, :2],
        inp_e["edge_attr"][:2],
    )
    inp_e["subgraph_node_batch"] = torch.zeros(3, dtype=torch.long)
    inp_e = with_beat_timing(inp_e)
    m_empty = RegionNodeMasks(
        pr=torch.tensor([True, False, False]),
        qrs=torch.tensor([False, True, False]),
        t=torch.tensor([False, False, True]),
    )
    ev_e = evaluate_eight_state_coalitions(_SumNodeModel(), inp_e, m_empty, target_class=0)
    assert ev_e.states[-1].empty_window_fractions is None
    assert ev_e.states[0].empty_window_fractions is not None
