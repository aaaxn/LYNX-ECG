"""Pathway ablations and rhythm swaps: what moves, what cannot, and no hook left behind."""

from __future__ import annotations

import pytest
import torch

from lynx_ecg.explain.pathways import (
    RHYTHM_SWAPS,
    evaluate_pathway_ablations,
    model_pathways,
    pathway_ablated,
    swap_rhythm_pathways,
)
from lynx_ecg.explain.timeline import equalize_rr, exam_inputs
from tests.fixtures.training import CLASS_NAMES, tiny_model
from tests.unit.test_explain_timeline_edits import make_timeline

pytestmark = pytest.mark.unit


def _setup(rhythm: str = "handcrafted"):
    torch.manual_seed(1)
    return tiny_model(rhythm=rhythm).eval(), exam_inputs(make_timeline())


def _logits(model, inputs) -> torch.Tensor:
    with torch.no_grad():
        return model(**inputs).logits[0]


@pytest.mark.parametrize(("rhythm", "pathways"), [("handcrafted", 5), ("learned", 4)])
def test_every_ablation_moves_the_logits_and_restores_the_model(rhythm, pathways) -> None:
    model, inputs = _setup(rhythm)
    base = _logits(model, inputs)
    out = evaluate_pathway_ablations(model, inputs, CLASS_NAMES)
    assert len(model_pathways(model)) == len(out["pathways"]) == pathways
    assert len(out["readout_branches"]) == 6
    for group in out.values():
        for name, delta in group.items():
            assert any(value != 0 for value in delta.values()), name
    assert torch.equal(_logits(model, inputs), base)

    with pytest.raises(RuntimeError), pathway_ablated(model, "cross_lead_mixing"):
        raise RuntimeError
    assert torch.equal(_logits(model, inputs), base)


def test_swapping_an_exam_with_itself_is_the_baseline_and_rhythm_moves_it() -> None:
    model, inputs = _setup()
    other = exam_inputs(equalize_rr(make_timeline()))
    base = _logits(model, inputs)
    for swap in RHYTHM_SWAPS:
        assert torch.equal(swap_rhythm_pathways(model, inputs, inputs, swap=swap), base)
        assert not torch.equal(swap_rhythm_pathways(model, inputs, other, swap=swap), base)
