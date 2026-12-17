from __future__ import annotations

import pytest
import torch

from explain.attribution import integrated_gradients
from explain.replicate import replicate_inputs
from models.hier_model import LynxECGModel
from tests.fixtures.hier_graph import (
    ring_subgraph_inputs as _ring_subgraphs,
)
from tests.fixtures.hier_graph import (
    single_exam_ring_inputs as _single_exam_inputs,
)
from tests.fixtures.hier_graph import (
    tiny_hier_model as _model,
)

pytestmark = pytest.mark.unit


def _two_exam_inputs() -> dict:
    base = _ring_subgraphs(5)
    base.update(
        subgraph_lead=torch.tensor([0, 0, 1, 1, 0]),
        subgraph_exam=torch.tensor([0, 0, 0, 0, 1]),
        batch_size=2,
    )
    return base


def _ig_reference(
    model: LynxECGModel,
    inputs: dict,
    *,
    target_class: int,
    target_exam: int,
    steps: int,
) -> tuple[torch.Tensor, torch.Tensor, float, float]:
    was_training = model.training
    model.eval()
    try:
        x = inputs["x"]
        baseline = torch.zeros_like(x)
        delta = x - baseline
        grad_sum = torch.zeros_like(x)
        for k in range(steps):
            alpha = (k + 0.5) / steps
            x_interp = (baseline + alpha * delta).detach().requires_grad_(True)
            logits = model(**{**inputs, "x": x_interp}).logits
            target_logit = logits[target_exam, target_class]
            (grad,) = torch.autograd.grad(target_logit, x_interp)
            grad_sum += grad
        avg_grad = grad_sum / steps
        feature_importance = delta * avg_grad
        node_importance = feature_importance.sum(dim=1)
        with torch.no_grad():
            f_x = model(**{**inputs, "x": x}).logits[target_exam, target_class]
            f_b = model(**{**inputs, "x": baseline}).logits[target_exam, target_class]
        prediction_gap = float(f_x - f_b)
        completeness_gap = abs(float(feature_importance.sum()) - prediction_gap)
    finally:
        model.train(was_training)
    return node_importance, feature_importance, prediction_gap, completeness_gap


def test_ig_batched_matches_sequential_reference():
    torch.manual_seed(7)
    model = _model()
    inputs = _two_exam_inputs()

    node_imp, feat_imp, pred_gap, comp_gap = _ig_reference(
        model, inputs, target_class=2, target_exam=1, steps=8
    )
    attr = integrated_gradients(
        model, inputs, target_class=2, target_exam=1, steps=8, micro_batch=3
    )

    assert torch.allclose(attr.node_importance, node_imp, rtol=1e-4, atol=1e-6)
    assert torch.allclose(attr.feature_importance, feat_imp, rtol=1e-4, atol=1e-6)
    assert attr.prediction_gap == pytest.approx(pred_gap, abs=1e-6)
    assert attr.completeness_gap == pytest.approx(comp_gap, abs=1e-6)
    assert attr.completeness_gap < 0.05


def test_replicate_inputs_offsets_independence_and_key_validation() -> None:
    torch.manual_seed(0)
    model = _model().eval()
    inputs = _single_exam_inputs()
    inputs["max_beat_nodes"] = 6
    rep = replicate_inputs(inputs, 3)
    n_nodes = inputs["x"].shape[0]
    assert (
        rep["x"].shape == (3 * n_nodes, 2) and rep["max_beat_nodes"] == 6 and rep["batch_size"] == 3
    )
    e = inputs["edge_index"].shape[1]
    assert torch.equal(rep["edge_index"][:, e : 2 * e], inputs["edge_index"] + n_nodes)
    with torch.no_grad():
        base = model(**inputs).logits[0]
        x_rep = rep["x"].clone()
        x_rep[n_nodes : 2 * n_nodes] = 0.0
        out = model(**{**rep, "x": x_rep}).logits
    assert torch.allclose(out[0], base, atol=1e-5) and torch.allclose(out[2], base, atol=1e-5)
    assert not torch.allclose(out[1], base, atol=1e-5)
    with pytest.raises(ValueError, match="unexpected keys"):
        replicate_inputs({**inputs, "bogus": torch.zeros(1)}, 2)


def _ig_reference_derived_edges(model, inputs, *, target_class, target_exam, steps, baseline):
    """Sequential IG where ``delta_y`` is recomputed from every interpolated ``x``."""
    src, dst = inputs["edge_index"]

    def run(x):
        edge_attr = torch.stack([inputs["edge_attr"][:, 0], x[dst, 0] - x[src, 0]], dim=1)
        return model(**{**inputs, "x": x, "edge_attr": edge_attr}).logits[target_exam, target_class]

    model.eval()
    x = inputs["x"]
    delta = x - baseline
    grad_sum = torch.zeros_like(x)
    for k in range(steps):
        x_interp = (baseline + (k + 0.5) / steps * delta).detach().requires_grad_(True)
        (grad,) = torch.autograd.grad(run(x_interp), x_interp)
        grad_sum += grad
    with torch.no_grad():
        gap = float(run(x) - run(baseline))
    return delta * grad_sum / steps, gap


def test_ig_recompute_derived_edges_matches_sequential_path_reference():
    torch.manual_seed(3)
    model = _model()
    inputs = _two_exam_inputs()
    baseline = 0.3 * torch.randn_like(inputs["x"])
    feat_ref, gap_ref = _ig_reference_derived_edges(
        model, inputs, target_class=1, target_exam=0, steps=8, baseline=baseline
    )
    attr = integrated_gradients(
        model,
        inputs,
        target_class=1,
        baseline=baseline,
        steps=8,
        micro_batch=3,
        recompute_derived_edges=True,
    )
    torch.testing.assert_close(attr.feature_importance, feat_ref, rtol=1e-4, atol=1e-6)
    assert attr.prediction_gap == pytest.approx(gap_ref, abs=1e-6)

    frozen = integrated_gradients(
        model, inputs, target_class=1, baseline=baseline, steps=8, micro_batch=3
    )
    assert not torch.allclose(frozen.feature_importance, attr.feature_importance, atol=1e-6)
    assert frozen.prediction_gap != pytest.approx(attr.prediction_gap, abs=1e-6)

    fine = integrated_gradients(
        model, inputs, target_class=1, baseline=baseline, steps=128, recompute_derived_edges=True
    )
    assert fine.completeness_gap < 0.02 * max(abs(fine.prediction_gap), 1e-3) + 1e-4


def test_ig_recompute_derived_edges_rejects_non_derived_edge_attr():
    model = _model()
    inputs = _two_exam_inputs()
    inputs["edge_attr"] = torch.zeros_like(inputs["edge_attr"])
    with pytest.raises(ValueError, match="delta_y"):
        integrated_gradients(model, inputs, target_class=0, recompute_derived_edges=True)
    inputs["edge_attr"] = torch.zeros((inputs["edge_index"].shape[1], 3))
    with pytest.raises(ValueError, match="2-column"):
        integrated_gradients(model, inputs, target_class=0, recompute_derived_edges=True)


def test_estimate_feature_medians_is_seeded_exact_and_bounded():
    from types import SimpleNamespace

    from explain.attribution import estimate_feature_medians

    exams = [
        SimpleNamespace(x=torch.tensor([[float(i), 10.0 * i, -1.0]] * (i + 1))) for i in range(6)
    ]
    med = estimate_feature_medians(exams, max_nodes=1000)
    all_x = torch.cat([e.x for e in exams]).double().numpy()
    import numpy as np

    np.testing.assert_allclose(med.numpy(), np.median(all_x, axis=0))
    assert med.dtype == torch.float32 and med.shape == (3,)

    a = estimate_feature_medians(exams, max_nodes=7, seed=5)
    b = estimate_feature_medians(exams, max_nodes=7, seed=5)
    assert torch.equal(a, b)
    assert a[2] == -1.0
    draws = {
        tuple(estimate_feature_medians(exams, max_nodes=7, seed=s).tolist()) for s in range(10)
    }
    assert len(draws) > 1
    with pytest.raises(ValueError, match="empty"):
        estimate_feature_medians([])
    with pytest.raises(ValueError, match="max_nodes"):
        estimate_feature_medians(exams, max_nodes=0)


def test_feature_median_baseline_ig_gap_is_logit_change_from_median_input():
    from types import SimpleNamespace

    from explain.attribution import estimate_feature_medians

    torch.manual_seed(1)
    model = _model().eval()
    inputs = _single_exam_inputs()
    medians = estimate_feature_medians([SimpleNamespace(x=inputs["x"])])
    baseline = medians.expand_as(inputs["x"]).clone()
    attr = integrated_gradients(model, inputs, target_class=0, baseline=baseline, steps=64)
    with torch.no_grad():
        gap = model(**inputs).logits[0, 0] - model(**{**inputs, "x": baseline}).logits[0, 0]
    assert attr.prediction_gap == pytest.approx(float(gap), abs=1e-5)
    assert attr.completeness_gap < 0.05 * max(abs(float(gap)), 1e-3) + 1e-4


def test_ig_recompute_derived_edges_freezes_dual_nvg_codes_and_restores_state():
    torch.manual_seed(11)
    model = _model().eval()
    inputs = _single_exam_inputs()
    src = torch.cat([inputs["edge_index"][0], torch.tensor([0, 2])])
    dst = torch.cat([inputs["edge_index"][1], torch.tensor([2, 0])])
    inputs["edge_index"] = torch.stack([src, dst])
    x = inputs["x"].clone()
    x[0, 0] = 0.0
    x[2, 0] = 1.0
    inputs["x"] = x
    dt = torch.cat([inputs["edge_attr"][:, 0], torch.tensor([0.2, -0.2])])
    inputs["edge_attr"] = torch.stack([dt, x[dst, 0] - x[src, 0]], dim=1)
    baseline = x.clone()
    baseline[0, 0] = 1.0
    baseline[2, 0] = -1.0

    attr = integrated_gradients(
        model,
        inputs,
        target_class=0,
        baseline=baseline,
        steps=64,
        recompute_derived_edges=True,
    )
    assert model.subgraph_encoder._frozen_codes_edge_attr is None
    assert model.subgraph_encoder._frozen_codes_subgraphs == 0
    assert attr.completeness_gap < 0.02 * max(abs(attr.prediction_gap), 1e-3) + 1e-4
