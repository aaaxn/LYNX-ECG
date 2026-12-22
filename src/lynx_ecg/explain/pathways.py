"""Ablate LYNX-ECG pathways and swap rhythm between exams with temporary forward hooks.

No weight is touched and every hook is removed even if the forward pass raises.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from typing import Any

import torch
import torch.nn as nn
from torch import Tensor

from lynx_ecg.model.lynx import LynxECGModel

READOUT_BRANCHES = ("early_pr", "normal_pr", "qrs", "st_t", "gate", "max")
RHYTHM_SWAPS = ("global_rhythm", "beat_timing_and_rhythm")


@contextmanager
def _removed(handles: list[torch.utils.hooks.RemovableHandle]) -> Iterator[None]:
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()


@torch.no_grad()
def _logits(model: LynxECGModel, inputs: dict[str, Any]) -> Tensor:
    return model(**inputs).logits[0]


@contextmanager
def readout_branch_ablated(model: LynxECGModel, branch: str) -> Iterator[None]:
    """Zero one ``[H]`` slice of the input of ``model.regional_readout.proj``."""
    width, j = model.regional_readout.proj.out_features, READOUT_BRANCHES.index(branch)

    def zero_slice(_module: nn.Module, args: tuple) -> tuple:
        pooled = args[0].clone()
        pooled[..., j * width : (j + 1) * width] = 0
        return (pooled, *args[1:])

    with _removed([model.regional_readout.proj.register_forward_pre_hook(zero_slice)]):
        yield


def _rhythm_module(model: LynxECGModel) -> nn.Module:
    axial = model.axial
    return axial.global_rhythm_proj if axial.rhythm == "handcrafted" else axial.interval_encoder


def model_pathways(model: LynxECGModel) -> tuple[str, ...]:
    timing = ("beat_timing_feat",) if model.axial.rhythm == "handcrafted" else ()
    return ("beat_morphology", *timing, "beat_time_bias", "global_rhythm", "cross_lead_mixing")


def _zero_output(_module: nn.Module, _args: tuple, output: Any) -> Any:
    if isinstance(output, tuple):
        return (torch.zeros_like(output[0]), *output[1:])
    return torch.zeros_like(output)


def _diagonal_lead_mask(_module: nn.Module, args: tuple) -> tuple:
    x, mask = args[0], args[1]
    n_leads = x.shape[1]
    diag = torch.eye(n_leads, dtype=torch.bool, device=mask.device)[None, None]
    mask = mask.expand(mask.shape[0], mask.shape[1], n_leads, n_leads)
    return (x, mask.masked_fill(~diag, float("-inf")).masked_fill(diag, 0.0), *args[2:])


@contextmanager
def pathway_ablated(model: LynxECGModel, pathway: str) -> Iterator[None]:
    """Cut one of :func:`model_pathways`.

    ``beat_morphology`` zeroes the beat embedding, ``beat_timing_feat`` the handcrafted beat
    features, ``beat_time_bias`` the relative-time attention bias, ``global_rhythm`` the exam
    rhythm vector, and ``cross_lead_mixing`` lets each lead attend only to itself.
    """
    axial = model.axial
    if pathway == "cross_lead_mixing":
        handles = [
            layer.register_forward_pre_hook(_diagonal_lead_mask) for layer in axial.lead_layers
        ]
    else:
        zeroed = {
            "beat_morphology": model.regional_readout,
            "beat_time_bias": axial.time_bias,
            "global_rhythm": _rhythm_module(model),
        }
        if axial.rhythm == "handcrafted":
            zeroed["beat_timing_feat"] = axial.beat_feature_proj
        handles = [zeroed[pathway].register_forward_hook(_zero_output)]
    with _removed(handles):
        yield


def evaluate_pathway_ablations(
    model: LynxECGModel, inputs: dict[str, Any], class_names: Sequence[str]
) -> dict[str, dict[str, dict[str, float]]]:
    """``ablated - base`` logit of each class for every readout branch and pathway."""
    base = _logits(model, inputs)
    groups = {
        "readout_branches": (readout_branch_ablated, READOUT_BRANCHES),
        "pathways": (pathway_ablated, model_pathways(model)),
    }
    out: dict[str, dict[str, dict[str, float]]] = {}
    for group, (ablated, names) in groups.items():
        out[group] = {}
        for name in names:
            with ablated(model, name):
                delta = (_logits(model, inputs) - base).tolist()
            out[group][name] = dict(zip(class_names, delta, strict=True))
    return out


def swap_rhythm_pathways(
    model: LynxECGModel,
    morph_inputs: dict[str, Any],
    rhythm_inputs: dict[str, Any],
    *,
    swap: str,
) -> Tensor:
    """Logits of ``morph_inputs`` with the exam rhythm vector of ``rhythm_inputs``.

    ``beat_timing_and_rhythm`` also takes ``beat_feat`` and ``beat_rpeak_t`` from
    ``rhythm_inputs``, so both exams need the same beats per lead.
    """
    if swap == "beat_timing_and_rhythm":
        timing = {key: rhythm_inputs[key] for key in ("beat_feat", "beat_rpeak_t")}
        morph_inputs = morph_inputs | timing
    module = _rhythm_module(model)
    captured: list[Tensor] = []

    def capture(_module: nn.Module, _args: tuple, output: Tensor) -> None:
        captured.append(output.detach())

    with _removed([module.register_forward_hook(capture)]):
        _logits(model, rhythm_inputs)
    (rhythm,) = captured

    def inject(_module: nn.Module, _args: tuple, output: Tensor) -> Tensor:
        return rhythm.to(output.dtype)

    with _removed([module.register_forward_hook(inject)]):
        return _logits(model, morph_inputs)
