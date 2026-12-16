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
