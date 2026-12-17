"""Hook-based readout-branch and pathway ablations, and causal rhythm swaps."""

from __future__ import annotations

import pytest
import torch

from explain.pathways import (
    MODEL_PATHWAYS,
    READOUT_BRANCHES,
    ablate_pathway,
    ablate_readout_branch,
    evaluate_pathway_ablations,
    pathway_ablated,
    swap_rhythm_pathways,
)
from models.axial import REGION_WINDOWS_S
from models.hier_model import LynxECGModel
from tests.fixtures.hier_graph import single_exam_ring_inputs, tiny_hier_model

pytestmark = pytest.mark.unit

CLASSES = ("a", "b", "c", "d", "e")


def _model(**kw) -> LynxECGModel:
    torch.manual_seed(0)
    return tiny_hier_model(**kw).eval()


def _inputs() -> dict:
    torch.manual_seed(1)
    return single_exam_ring_inputs()


def _logits(model: LynxECGModel, inputs: dict) -> torch.Tensor:
    with torch.no_grad():
        return model(**inputs).logits


def _hook_count(model: LynxECGModel) -> int:
    return sum(len(m._forward_hooks) + len(m._forward_pre_hooks) for m in model.modules())


def _snapshot(model: LynxECGModel) -> dict[str, torch.Tensor]:
    return {k: v.clone() for k, v in model.state_dict().items()}


def test_readout_branches_match_the_proj_layout() -> None:
    model = _model()
    assert len(READOUT_BRANCHES) == len(REGION_WINDOWS_S) + 2
    assert model.regional_readout.proj.in_features == len(READOUT_BRANCHES) * 16


@pytest.mark.parametrize("branch", READOUT_BRANCHES)
def test_each_active_readout_branch_moves_the_logits(branch: str) -> None:
    model, inputs = _model(), _inputs()
    before = _snapshot(model)
    ablated = ablate_readout_branch(model, inputs, branch)
    assert ablated.shape == (1, 5)
    assert not torch.allclose(ablated, _logits(model, inputs))
    assert _hook_count(model) == 0
    assert all(torch.equal(v, before[k]) for k, v in model.state_dict().items())


@pytest.mark.parametrize("branch", READOUT_BRANCHES)
def test_an_unused_readout_branch_gives_exactly_zero_delta(branch: str) -> None:
    model, inputs = _model(), _inputs()
    j = READOUT_BRANCHES.index(branch)
    with torch.no_grad():
        model.regional_readout.proj.weight[:, j * 16 : (j + 1) * 16] = 0
    assert torch.equal(ablate_readout_branch(model, inputs, branch), _logits(model, inputs))
    other = READOUT_BRANCHES[(j + 1) % len(READOUT_BRANCHES)]
    assert not torch.equal(ablate_readout_branch(model, inputs, other), _logits(model, inputs))


def test_readout_branch_zeros_only_its_slice() -> None:
    model, inputs = _model(), _inputs()
    seen: list[torch.Tensor] = []
    handle = model.regional_readout.proj.register_forward_hook(
        lambda _m, args, _out: seen.append(args[0].clone())
    )
    try:
        _logits(model, inputs)
        ablate_readout_branch(model, inputs, "qrs")
    finally:
        handle.remove()
    clean, ablated = seen
    j = READOUT_BRANCHES.index("qrs")
    cols = torch.zeros(clean.shape[1], dtype=torch.bool)
    cols[j * 16 : (j + 1) * 16] = True
    assert bool((clean[:, cols] != 0).any())
    assert bool((ablated[:, cols] == 0).all())
    assert torch.equal(ablated[:, ~cols], clean[:, ~cols])


@pytest.mark.parametrize("pathway", MODEL_PATHWAYS)
def test_each_active_pathway_moves_the_logits_and_restores(pathway: str) -> None:
    model, inputs = _model(), _inputs()
    before = _snapshot(model)
    base = _logits(model, inputs)
    ablated = ablate_pathway(model, inputs, pathway)
    assert ablated.shape == base.shape
    assert not torch.allclose(ablated, base)
    assert _hook_count(model) == 0
    assert torch.equal(_logits(model, inputs), base)
    assert all(torch.equal(v, before[k]) for k, v in model.state_dict().items())


def _silence(model: LynxECGModel, pathway: str) -> LynxECGModel:
    """Make ``pathway`` a no-op through the weights, so cutting it must change nothing."""
    axial = model.axial
    with torch.no_grad():
        if pathway == "beat_timing_feat":
            axial.beat_feature_proj.weight.zero_()
            axial.beat_feature_proj.bias.zero_()
        elif pathway == "beat_time_bias":
            axial.time_bias[-1].weight.zero_()
            axial.time_bias[-1].bias.zero_()
        elif pathway == "global_rhythm":
            axial.global_rhythm_proj[-1].weight.zero_()
            axial.global_rhythm_proj[-1].bias.zero_()
        elif pathway == "beat_morphology":
            model.regional_readout.proj.weight.zero_()
            model.regional_readout.proj.bias.zero_()
    return model


@pytest.mark.parametrize("pathway", ["beat_timing_feat", "beat_time_bias", "global_rhythm"])
def test_a_silenced_pathway_gives_exactly_zero_delta(pathway: str) -> None:
    model, inputs = _silence(_model(), pathway), _inputs()
    assert torch.equal(ablate_pathway(model, inputs, pathway), _logits(model, inputs))


def test_silenced_morphology_and_missing_lead_layers_give_zero_delta() -> None:
    model, inputs = _silence(_model(), "beat_morphology"), _inputs()
    assert torch.equal(ablate_pathway(model, inputs, "beat_morphology"), _logits(model, inputs))
    torch.manual_seed(0)
    no_mixing = LynxECGModel(
        num_classes=5, num_leads=2, hidden_channels=16, beat_encoder_layers=1,
        beat_encoder_mlp_hidden=32, beat_encoder_heads=2, axial_heads=2, axial_lead_layers=0,
    ).eval()  # fmt: skip
    assert torch.equal(
        ablate_pathway(no_mixing, inputs, "cross_lead_mixing"), _logits(no_mixing, inputs)
    )


def test_cross_lead_mixing_is_a_no_op_on_a_single_lead() -> None:
    model = _model()
    inputs = _inputs()
    inputs["subgraph_lead"] = torch.zeros(4, dtype=torch.long)
    base = _logits(model, inputs)
    torch.testing.assert_close(
        ablate_pathway(model, inputs, "cross_lead_mixing"), base, atol=1e-6, rtol=0
    )
    with pathway_ablated(model, "cross_lead_mixing"), torch.no_grad():
        out = model(**inputs, return_attention=True)
    assert torch.isfinite(out.logits).all()
    assert out.attention is not None and out.attention.lead_self_attn is not None
    assert all(torch.isfinite(m).all() for m in out.attention.lead_self_attn)


@pytest.mark.parametrize(
    ("kind", "name"), [*(("branch", b) for b in READOUT_BRANCHES), *(("pathway", p) for p in MODEL_PATHWAYS)]
)  # fmt: skip
def test_hooks_are_removed_when_the_forward_raises(kind: str, name: str) -> None:
    model, inputs = _model(), _inputs()
    base = _logits(model, inputs)
    model.train()
    broken = {**inputs, "beat_feat": inputs["beat_feat"][:, :1]}
    with pytest.raises(RuntimeError):
        if kind == "branch":
            ablate_readout_branch(model, broken, name)
        else:
            ablate_pathway(model, broken, name)
    assert _hook_count(model) == 0
    assert model.training, "the caller's train mode is restored"
    model.eval()
    assert torch.equal(_logits(model, inputs), base)


def test_unknown_names_are_rejected_before_any_hook() -> None:
    model, inputs = _model(), _inputs()
    with pytest.raises(ValueError, match="readout branch"):
        ablate_readout_branch(model, inputs, "p_wave")
    with pytest.raises(ValueError, match="pathway"):
        ablate_pathway(model, inputs, "nope")
    assert _hook_count(model) == 0


def test_evaluate_pathway_ablations_reports_deltas_per_class() -> None:
    model, inputs = _model(), _inputs()
    out = evaluate_pathway_ablations(model, inputs, CLASSES)
    base = _logits(model, inputs)
    assert out["class_names"] == list(CLASSES)
    assert out["baseline_logits"]["c"] == pytest.approx([float(base[0, 2])])
    assert set(out["readout_branches"]) == set(READOUT_BRANCHES)
    assert set(out["pathways"]) == set(MODEL_PATHWAYS)
    qrs = ablate_readout_branch(model, inputs, "qrs") - base
    assert out["readout_branches"]["qrs"]["e"] == pytest.approx([float(qrs[0, 4])])
    rhythm = ablate_pathway(model, inputs, "global_rhythm") - base
    assert out["pathways"]["global_rhythm"]["a"] == pytest.approx([float(rhythm[0, 0])])
    assert _hook_count(model) == 0
    with pytest.raises(ValueError, match="class names"):
        evaluate_pathway_ablations(model, inputs, CLASSES[:2])


def _irregular(inputs: dict) -> dict:
    return {
        **inputs,
        "beat_rpeak_t": torch.tensor([0.0, 0.45, 0.1, 1.4]),
        "beat_feat": inputs["beat_feat"].flip(0) + 0.3,
    }


@pytest.mark.parametrize("swap", ["global_rhythm", "beat_timing_and_rhythm"])
def test_swapping_an_exam_with_itself_is_exactly_the_baseline(swap: str) -> None:
    model, inputs = _model(), _inputs()
    same = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in inputs.items()}
    swapped = swap_rhythm_pathways(model, inputs, same, swap=swap)  # type: ignore[arg-type]
    assert torch.equal(swapped - _logits(model, inputs), torch.zeros(1, 5))
    assert _hook_count(model) == 0


def test_global_rhythm_swap_moves_the_logits_only_through_the_rhythm_context() -> None:
    model, inputs = _model(), _inputs()
    rhythm = _irregular(inputs)
    swapped = swap_rhythm_pathways(model, inputs, rhythm, swap="global_rhythm")
    base, other = _logits(model, inputs), _logits(model, rhythm)
    assert not torch.allclose(swapped, base)
    assert not torch.allclose(swapped, other)
    _silence(model, "global_rhythm")
    swapped = swap_rhythm_pathways(model, inputs, rhythm, swap="global_rhythm")
    assert torch.equal(swapped, _logits(model, inputs))


def test_full_timing_swap_reproduces_the_rhythm_exam_when_morphology_is_shared() -> None:
    model, inputs = _model(), _inputs()
    rhythm = _irregular(inputs)
    swapped = swap_rhythm_pathways(model, inputs, rhythm, swap="beat_timing_and_rhythm")
    torch.testing.assert_close(swapped, _logits(model, rhythm), atol=1e-6, rtol=0)
    back = swap_rhythm_pathways(model, rhythm, inputs, swap="beat_timing_and_rhythm")
    torch.testing.assert_close(back, _logits(model, inputs), atol=1e-6, rtol=0)


def test_swap_rejects_mismatched_layouts() -> None:
    model, inputs = _model(), _inputs()
    shifted = {**inputs, "subgraph_lead": torch.tensor([0, 1, 1, 1])}
    with pytest.raises(ValueError, match="subgraph_lead"):
        swap_rhythm_pathways(model, inputs, shifted, swap="beat_timing_and_rhythm")
    swap_rhythm_pathways(model, inputs, shifted, swap="global_rhythm")
    with pytest.raises(ValueError, match="swap"):
        swap_rhythm_pathways(model, inputs, inputs, swap="morphology")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="batch_size"):
        swap_rhythm_pathways(model, inputs, {**inputs, "batch_size": 2}, swap="global_rhythm")
    assert _hook_count(model) == 0
