"""Integrated Gradients against plain autograd, and completeness."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from lynx_ecg.explain.attribution import estimate_feature_medians, node_integrated_gradients
from lynx_ecg.explain.node_time import (
    TimeAmplitudeAttribution,
    baseline_times,
    fixed_readout_windows,
    model_inputs,
    node_variables,
    regional_time_amp_summary,
    time_amp_integrated_gradients,
)
from lynx_ecg.explain.timeline import exam_inputs
from tests.fixtures.training import tiny_model
from tests.unit.test_explain_timeline_edits import make_timeline

pytestmark = pytest.mark.unit


def _setup():
    return tiny_model().eval(), make_timeline((1.0, 1.1))


@pytest.mark.parametrize("derived", [False, True])
def test_node_ig_matches_a_sequential_autograd_path(derived: bool) -> None:
    model, timeline = _setup()
    inputs = exam_inputs(timeline)
    x = inputs["x"]
    src, dst = inputs["edge_index"]
    encoder = model.subgraph_encoder

    def at(values: torch.Tensor) -> torch.Tensor:
        edge_attr = inputs["edge_attr"]
        if derived:
            edge_attr = torch.stack([edge_attr[:, 0], values[dst, 0] - values[src, 0]], dim=1)
        return model(**{**inputs, "x": values, "edge_attr": edge_attr}).logits[0, 2]

    steps = 11
    gradient = torch.zeros_like(x)
    with encoder.fixed_pair_codes(inputs["edge_attr"]):
        for k in range(steps):
            point = (x * (k + 0.5) / steps).requires_grad_(True)
            gradient += torch.autograd.grad(at(point), point)[0]
        with torch.no_grad():
            gap = float(at(x) - at(torch.zeros_like(x)))

    importance, prediction_gap, completeness_gap = node_integrated_gradients(
        model, inputs, target_class=2, steps=steps, derived_edges=derived
    )
    torch.testing.assert_close(importance, (x * gradient / steps).sum(1), rtol=1e-4, atol=1e-6)
    assert prediction_gap == pytest.approx(gap, abs=1e-5)
    assert completeness_gap == pytest.approx(abs(float(importance.sum()) - gap), abs=1e-5)


class FiveExams:
    """A dataset of five exams of three nodes, where exam ``i`` has the features ``(i, 1)``."""

    def __len__(self) -> int:
        return 5

    def __getitems__(self, items: list[int]) -> SimpleNamespace:
        return SimpleNamespace(x=torch.tensor([[float(items[0]), 1.0]] * 3))


def test_node_ig_is_complete_and_the_median_baseline_is_exact() -> None:
    model, timeline = _setup()
    inputs = exam_inputs(timeline)
    exams = FiveExams()
    assert estimate_feature_medians(exams).tolist() == [2.0, 1.0]
    assert torch.equal(
        estimate_feature_medians(exams, max_nodes=4), estimate_feature_medians(exams, max_nodes=4)
    )
    baseline = inputs["x"].median(0).values.expand_as(inputs["x"])
    _, gap, completeness_gap = node_integrated_gradients(
        model, inputs, target_class=1, baseline=baseline, steps=128, derived_edges=True
    )
    assert completeness_gap <= 0.02 * abs(gap) + 1e-4


@pytest.mark.parametrize("baseline", ["median", "contracted"])
def test_time_amplitude_ig_sums_to_the_logit_change(baseline: str) -> None:
    model, timeline = _setup()
    variables = node_variables(timeline)
    t_base, a_base = baseline_times(variables, baseline), torch.zeros_like(variables.amp)
    result = time_amp_integrated_gradients(model, variables, t_base, a_base, 2, steps=32)
    with torch.no_grad(), fixed_readout_windows(model, variables.inputs["node_rpeak_t"]):
        ends = [
            float(model(**model_inputs(variables, t, a)).logits[0, 2])
            for t, a in ((variables.node_t, variables.amp), (t_base, a_base))
        ]
    assert [result.f_input, result.f_baseline] == pytest.approx(ends, abs=1e-5)
    gap = ends[0] - ends[1]
    assert abs(float(result.time.sum() + result.amp.sum()) - gap) <= 0.011 * abs(gap)
    assert result.gradients <= 256


def test_contracted_baseline_shrinks_beats_towards_their_median() -> None:
    variables = node_variables(_setup()[1])
    contracted = baseline_times(variables, "contracted")
    beat = variables.inputs["subgraph_node_batch"]
    same = beat[1:] == beat[:-1]
    torch.testing.assert_close(
        contracted.diff()[same], 0.1 * variables.node_t.diff()[same], rtol=1e-3, atol=1e-6
    )
    for s in range(int(beat.max()) + 1):
        assert np.median(contracted[beat == s].numpy()) == pytest.approx(
            np.median(variables.node_t[beat == s].numpy()), abs=1e-6
        )


def test_regional_time_amplitude_summary() -> None:
    time = torch.tensor([1.0, -2.0, 3.0, 0.0, -4.0, 0.0])
    amp = torch.tensor([0.0, 1.0, 1.0, -1.0, 0.0, 1.0])
    result = TimeAmplitudeAttribution(time, amp, time, amp, 0.0, 0.0, 0.0, 0)
    masks = {
        "pr": torch.tensor([True, True, False, False, False, False]),
        "qrs": torch.tensor([False, False, True, False, False, False]),
        "t": torch.zeros(6, dtype=torch.bool),
    }
    out = regional_time_amp_summary(result, masks)
    assert (out["pr"]["time_sum"], out["pr"]["time_abs"]) == (-1.0, 3.0)
    assert out["pr"]["time_share"] == pytest.approx(0.3)
    assert out["pr"]["time_lift"] == pytest.approx(0.3 / (2 / 6))
    assert out["qrs"]["amp_lift"] == pytest.approx((1 / 4) / (1 / 6))
    assert np.isnan(out["t"]["time_lift"])
