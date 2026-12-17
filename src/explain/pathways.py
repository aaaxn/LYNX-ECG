"""Mechanistic pathway ablation and causal rhythm swaps for LYNX v3 via forward hooks.

Every intervention is a temporary PyTorch hook: no weight is touched, and each hook is removed
in a ``finally`` block, so the model is unchanged after a call even if the forward raises.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from typing import Any, Literal

import torch
import torch.nn as nn
from torch import Tensor

from explain._inputs import validate_input_keys
from models.hier_model import LynxECGModel

READOUT_BRANCHES: tuple[str, ...] = ("early_pr", "normal_pr", "qrs", "st_t", "gate", "max")
MODEL_PATHWAYS: tuple[str, ...] = (
    "beat_morphology",
    "beat_timing_feat",
    "beat_time_bias",
    "global_rhythm",
    "cross_lead_mixing",
)
RhythmSwap = Literal["global_rhythm", "beat_timing_and_rhythm"]
RHYTHM_SWAPS: tuple[str, ...] = ("global_rhythm", "beat_timing_and_rhythm")


def _replace_output(output: Any, value: Tensor) -> Any:
    """``value`` in place of the main tensor of ``output`` (a tensor or a tuple led by one)."""
    if isinstance(output, tuple):
        return (value, *output[1:])
    return value


def _zero_output(_module: nn.Module, _args: tuple, output: Any) -> Any:
    main = output[0] if isinstance(output, tuple) else output
    return _replace_output(output, torch.zeros_like(main))


def _diagonal_lead_mask(_module: nn.Module, args: tuple) -> tuple:
    x, mask = args[0], args[1]
    n_leads = x.shape[1]
    diag = torch.eye(n_leads, dtype=torch.bool, device=mask.device)
    diag_mask = (
        mask.expand(mask.shape[0], mask.shape[1], n_leads, n_leads)
        .masked_fill(~diag[None, None, :, :], float("-inf"))
        .masked_fill(diag[None, None, :, :], 0.0)
    )
    return (x, diag_mask, *args[2:])


@contextmanager
def _hooked(register: Callable[[], list[torch.utils.hooks.RemovableHandle]]) -> Iterator[None]:
    handles: list[torch.utils.hooks.RemovableHandle] = []
    try:
        handles = register()
        yield
    finally:
        for handle in handles:
            handle.remove()


def _readout_slice(model: LynxECGModel, branch: str) -> slice:
    if branch not in READOUT_BRANCHES:
        raise ValueError(f"unknown readout branch {branch!r}; expected one of {READOUT_BRANCHES}")
    width = model.hidden_channels
    in_features = model.regional_readout.proj.in_features
    if in_features != len(READOUT_BRANCHES) * width:
        raise ValueError(
            f"regional readout reads {in_features} features, not "
            f"{len(READOUT_BRANCHES)} x {width}; READOUT_BRANCHES does not apply"
        )
    j = READOUT_BRANCHES.index(branch)
    return slice(j * width, (j + 1) * width)


@contextmanager
def readout_branch_ablated(model: LynxECGModel, branch: str) -> Iterator[None]:
    """Zero one ``[H]`` slice of the input of ``model.regional_readout.proj``."""
    cols = _readout_slice(model, branch)

    def zero_slice(_module: nn.Module, args: tuple) -> tuple:
        pooled = args[0].clone()
        pooled[..., cols] = 0
        return (pooled, *args[1:])

    with _hooked(lambda: [model.regional_readout.proj.register_forward_pre_hook(zero_slice)]):
        yield


@contextmanager
def pathway_ablated(model: LynxECGModel, pathway: str) -> Iterator[None]:
    """Cut one of :data:`MODEL_PATHWAYS` for the duration of the context."""
    axial = model.axial
    zeroed: dict[str, nn.Module] = {
        "beat_morphology": model.regional_readout,
        "beat_timing_feat": axial.beat_feature_proj,
        "beat_time_bias": axial.time_bias,
        "global_rhythm": axial.global_rhythm_proj,
    }
    if pathway in zeroed:
        module = zeroed[pathway]
        with _hooked(lambda: [module.register_forward_hook(_zero_output)]):
            yield
    elif pathway == "cross_lead_mixing":
        with _hooked(
            lambda: [
                layer.register_forward_pre_hook(_diagonal_lead_mask) for layer in axial.lead_layers
            ]
        ):
            yield
    else:
        raise ValueError(f"unknown pathway {pathway!r}; expected one of {MODEL_PATHWAYS}")


@torch.no_grad()
def _logits(model: LynxECGModel, inputs: dict[str, Any]) -> Tensor:
    validate_input_keys(inputs)
    was_training = model.training
    model.eval()
    try:
        return model(**inputs).logits
    finally:
        model.train(was_training)


def ablate_readout_branch(model: LynxECGModel, inputs: dict[str, Any], branch: str) -> Tensor:
    """Eval logits ``[B, C]`` with one :data:`READOUT_BRANCHES` slice zeroed before ``proj``."""
    with readout_branch_ablated(model, branch):
        return _logits(model, inputs)


def ablate_pathway(model: LynxECGModel, inputs: dict[str, Any], pathway: str) -> Tensor:
    """Eval logits ``[B, C]`` with one :data:`MODEL_PATHWAYS` pathway cut.

    - ``beat_morphology``: zero the ``RegionalReadout`` beat embedding, so beat tokens hold only
      the lead embedding and the beat timing features.
    - ``beat_timing_feat``: zero ``axial.beat_feature_proj``.
    - ``beat_time_bias``: zero ``axial.time_bias``, the relative-time attention bias of the
      beat layers (absent beats stay masked).
    - ``global_rhythm``: zero ``axial.global_rhythm_proj``.
    - ``cross_lead_mixing``: mask off-diagonal attention in ``axial.lead_layers`` so each
      lead attends only to itself and keeps its own FFN residual without cross-lead mixing.
    """
    with pathway_ablated(model, pathway):
        return _logits(model, inputs)


def evaluate_pathway_ablations(
    model: LynxECGModel, inputs: dict[str, Any], class_names: Sequence[str]
) -> dict[str, Any]:
    """Baseline logits and every readout-branch and pathway ablation as ``ablated - base``.

    Each class maps to one value per exam of the batch.
    """
    if len(class_names) != model.num_classes:
        raise ValueError(f"expected {model.num_classes} class names, got {len(class_names)}")
    base = _logits(model, inputs)

    def per_class(values: Tensor) -> dict[str, list[float]]:
        return {name: values[:, c].tolist() for c, name in enumerate(class_names)}

    return {
        "class_names": list(class_names),
        "baseline_logits": per_class(base),
        "readout_branches": {
            branch: per_class(ablate_readout_branch(model, inputs, branch) - base)
            for branch in READOUT_BRANCHES
        },
        "pathways": {
            pathway: per_class(ablate_pathway(model, inputs, pathway) - base)
            for pathway in MODEL_PATHWAYS
        },
    }


def swap_rhythm_pathways(
    model: LynxECGModel,
    morph_inputs: dict[str, Any],
    rhythm_inputs: dict[str, Any],
    *,
    swap: RhythmSwap,
) -> Tensor:
    """Eval logits ``[B, C]`` of ``morph_inputs`` with the rhythm of ``rhythm_inputs``.

    ``global_rhythm`` injects the ``axial.global_rhythm_proj`` output of ``rhythm_inputs``;
    the two inputs need only the same batch size. ``beat_timing_and_rhythm`` also takes
    ``beat_feat`` and ``beat_rpeak_t`` from ``rhythm_inputs`` (so the beat features and the
    relative-time attention bias follow the rhythm exam), which needs the same beats per lead:
    equal ``subgraph_lead`` and ``subgraph_exam``.
    """
    if swap not in RHYTHM_SWAPS:
        raise ValueError(f"unknown swap {swap!r}; expected one of {RHYTHM_SWAPS}")
    validate_input_keys(morph_inputs)
    validate_input_keys(rhythm_inputs)
    if int(morph_inputs["batch_size"]) != int(rhythm_inputs["batch_size"]):
        raise ValueError("morph_inputs and rhythm_inputs must share batch_size")
    run_inputs = morph_inputs
    if swap == "beat_timing_and_rhythm":
        for key in ("subgraph_lead", "subgraph_exam"):
            if not torch.equal(morph_inputs[key], rhythm_inputs[key]):
                raise ValueError(f"beat_timing_and_rhythm needs equal {key} in both inputs")
        run_inputs = {
            **morph_inputs,
            "beat_feat": rhythm_inputs["beat_feat"],
            "beat_rpeak_t": rhythm_inputs["beat_rpeak_t"],
        }

    rhythm_proj = model.axial.global_rhythm_proj
    captured: list[Tensor] = []

    def capture(_module: nn.Module, _args: tuple, output: Tensor) -> None:
        captured.append(output.detach())

    with _hooked(lambda: [rhythm_proj.register_forward_hook(capture)]):
        _logits(model, rhythm_inputs)
    (rhythm,) = captured

    def inject(_module: nn.Module, _args: tuple, output: Tensor) -> Tensor:
        return rhythm.to(output.dtype)

    with _hooked(lambda: [rhythm_proj.register_forward_hook(inject)]):
        return _logits(model, run_inputs)
