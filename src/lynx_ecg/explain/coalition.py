"""The exact PR-QRS-T deletion game: eight states, Shapley values and factorial effects."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch

from lynx_ecg.explain.occlusion import EmptyExamError, delete_nodes
from lynx_ecg.explain.regions import REGION_ORDER
from lynx_ecg.explain.timeline import ExamTimeline
from lynx_ecg.model.beat_lead import REGION_WINDOWS_S
from lynx_ecg.model.lynx import LynxECGModel

# Each state names the regions deleted from the exam.
STATES = ("intact", "pr", "qrs", "t", "pr+qrs", "pr+t", "qrs+t", "pr+qrs+t")
_DELETED: dict[str, frozenset[str]] = {s: frozenset(s.split("+")) - {"intact"} for s in STATES}
_STATE_OF: dict[frozenset[str], str] = {regions: state for state, regions in _DELETED.items()}
PreparedState = tuple[str, dict[str, Any] | None, dict[str, Any]]


def empty_readout_window_fraction(
    node_rpeak_t: torch.Tensor, subgraph_node_batch: torch.Tensor, num_subgraphs: int
) -> dict[str, float]:
    """Fraction of beats with no node in each regional readout window of the model.

    An empty window pools to zero, so a deletion that empties windows also changes the
    readout's input distribution.
    """
    out: dict[str, float] = {}
    for lo, hi in REGION_WINDOWS_S:
        inside = (node_rpeak_t >= lo) & (node_rpeak_t < hi)
        counts = torch.bincount(subgraph_node_batch[inside], minlength=num_subgraphs)
        out[f"[{lo:g},{hi:g})"] = float((counts == 0).double().mean())
    return out


def prepare_deletions(
    inputs: dict[str, Any],
    masks: dict[str, torch.Tensor],
    timeline: ExamTimeline,
    coords: tuple[np.ndarray, np.ndarray],
) -> list[PreparedState]:
    """Build the eight deletion states once, so every seed scores the same inputs."""
    prepared: list[PreparedState] = []
    for state in STATES:
        remove = torch.zeros_like(masks["pr"])
        for region in _DELETED[state]:
            remove |= masks[region]
        info: dict[str, Any] = {
            "removed_nodes": int(remove.sum()),
            "removed_subgraphs": None,
            "empty_window_fractions": None,
        }
        try:
            deleted, emptied = (inputs, 0)
            if _DELETED[state]:
                deleted, emptied = delete_nodes(inputs, remove, timeline, coords)
        except EmptyExamError:
            prepared.append((state, None, info))
            continue
        info["removed_subgraphs"] = emptied
        info["empty_window_fractions"] = empty_readout_window_fraction(
            deleted["node_rpeak_t"],
            deleted["subgraph_node_batch"],
            deleted["subgraph_lead"].shape[0],
        )
        prepared.append((state, deleted, info))
    return prepared


@torch.no_grad()
def score_deletions(
    model: LynxECGModel, prepared: Sequence[PreparedState], classes: Sequence[int]
) -> dict[int, dict[str, dict[str, Any]]]:
    """Target logit and audit counts of every state for every class, from an eval-mode model."""
    out: dict[int, dict[str, dict[str, Any]]] = {c: {} for c in classes}
    for state, inputs, info in prepared:
        logits = None if inputs is None else model(**inputs).logits[0]
        for c in classes:
            value = None if logits is None else float(logits[c])
            failure = "empty_exam" if value is None else None
            if value is not None and not math.isfinite(value):
                value, failure = None, "non_finite_score"
            out[c][state] = {"logit": value, **info, "failure": failure}
    return out


def exact_regional_shapley(values: dict[str, float]) -> dict[str, Any]:
    """Allocate the deletion game's joint logit drop to PR, QRS and T."""

    def marginal(region: str, context: frozenset[str]) -> float:
        return values[_STATE_OF[context]] - values[_STATE_OF[context | {region}]]

    contributions: dict[str, float] = {}
    for region in REGION_ORDER:
        first, second = (other for other in REGION_ORDER if other != region)
        contributions[region] = (
            2.0 * marginal(region, frozenset())
            + marginal(region, frozenset({first}))
            + marginal(region, frozenset({second}))
            + 2.0 * marginal(region, frozenset({first, second}))
        ) / 6.0

    interactions: dict[str, float] = {}
    for pair in ("pr+qrs", "pr+t", "qrs+t"):
        first, second = pair.split("+")
        (third,) = set(REGION_ORDER) - {first, second}
        without = marginal(first, frozenset({second})) - marginal(first, frozenset())
        with_third = marginal(first, frozenset({second, third})) - marginal(
            first, frozenset({third})
        )
        interactions[pair] = (without + with_third) / 2.0

    joint_drop = values["intact"] - values["pr+qrs+t"]
    return {
        "contributions_logit": contributions,
        "joint_drop_logit": joint_drop,
        "efficiency_error": sum(contributions.values()) - joint_drop,
        "pair_interactions_logit": interactions,
    }


def factorial_effects(values: dict[str, float]) -> dict[str, Any]:
    """Decompose the eight states into a grand mean and seven orthogonal effects."""
    effects: dict[str, float] = {}
    for state in STATES[1:]:
        contrast = 0.0
        for other in STATES:
            sign = math.prod(-1.0 if r in _DELETED[other] else 1.0 for r in state.split("+"))
            contrast += sign * values[other]
        effects[state.replace("+", "*")] = contrast / 4.0
    return {
        "factorial_grand_mean": sum(values[s] for s in STATES) / 8.0,
        "factorial_effects": effects,
    }


def shapley_entry(states: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """The JSON entry of one class: allocations when every state is defined, else the reason."""
    for state, entry in states.items():
        if entry["logit"] is None:
            error = f"coalition state {state!r} is undefined: {entry['failure']}"
            return {"error": error, "states": states}
    values = {state: states[state]["logit"] for state in STATES}
    return {**exact_regional_shapley(values), **factorial_effects(values), "states": states}
