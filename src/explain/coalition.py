from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from config.train_models import SubgraphRepresentationConfig
from explain.ecg_taxonomy import (
    REGION_ORDER,
    REGION_PAIR_STATE_ORDER,
    SINGLE_PAIR_STATE_ORDER,
    ECGRegion,
)
from explain.occlusion import (
    CascadingNodeDeletionResult,
    EmptyExamError,
    TargetScore,
    delete_nodes_with_cascade,
    empty_readout_window_fraction,
    target_scores,
)
from explain.region_intervention import RegionNodeMasks
from models.hier_model import LynxECGModel

SINGLE_PAIR_STATE_REGIONS = {
    state: tuple(ECGRegion(part) for part in state.split("+")) if state != "intact" else ()
    for state in SINGLE_PAIR_STATE_ORDER
}
EIGHT_STATE_ORDER = (*SINGLE_PAIR_STATE_ORDER, "pr+qrs+t")
FACTORIAL_TERM_ORDER = tuple(state.replace("+", "*") for state in EIGHT_STATE_ORDER[1:])
EIGHT_STATE_REGIONS = {**SINGLE_PAIR_STATE_REGIONS, "pr+qrs+t": tuple(ECGRegion)}
_STATE_BY_REGIONS = {
    frozenset(region.value for region in regions): state
    for state, regions in EIGHT_STATE_REGIONS.items()
}


@dataclass(frozen=True)
class ExactRegionalShapley:
    contributions: dict[str, float]
    joint_drop: float
    efficiency_error: float
    pair_interactions: dict[str, float]


@dataclass(frozen=True)
class FactorialEffects:
    grand_mean: float
    effects: dict[str, float]


@dataclass(frozen=True)
class CoalitionStateScore:
    state: str
    regions: tuple[ECGRegion, ...]
    score: TargetScore | None
    removed_nodes: int
    removed_subgraphs: int | None
    failure: Literal["empty_exam", "non_finite_score"] | None
    empty_window_fractions: dict[str, float] | None = None


@dataclass(frozen=True)
class CoalitionEvaluation:
    states: tuple[CoalitionStateScore, ...]

    def score_values(self, scale: str) -> dict[str, float]:
        if scale not in {"probability", "logit"}:
            raise ValueError(f"scale must be 'probability' or 'logit', got {scale!r}")
        values: dict[str, float] = {}
        for state in self.states:
            if state.score is None:
                raise ValueError(f"coalition state {state.state!r} is undefined: {state.failure}")
            values[state.state] = float(getattr(state.score, scale))
        return values


@dataclass(frozen=True)
class PreparedCoalitionState:
    """Model-independent deletion inputs and window diagnostics for one coalition state."""

    state: str
    regions: tuple[ECGRegion, ...]
    deletion: CascadingNodeDeletionResult | None
    removed_nodes: int
    empty_window_fractions: dict[str, float] | None
    failure: Literal["empty_exam"] | None = None


def prepare_eight_state_deletions(
    inputs: dict[str, Any],
    masks: RegionNodeMasks,
    *,
    representation: SubgraphRepresentationConfig | None = None,
    exact_coords: tuple[np.ndarray, np.ndarray] | None = None,
    edge_attr_names: Sequence[str] = ("delta_t", "delta_y"),
    node_feature_names: Sequence[str] = (),
    rebuild_visibility: bool = True,
) -> tuple[PreparedCoalitionState, ...]:
    """Build the eight PR/QRS/T deletion states once so multiple seeds can score them."""
    prepared: list[PreparedCoalitionState] = []
    for state in EIGHT_STATE_ORDER:
        regions = EIGHT_STATE_REGIONS[state]
        if regions:
            remove_mask = masks.for_coalition(set(regions))
            try:
                deletion = delete_nodes_with_cascade(
                    inputs,
                    remove_mask,
                    representation=representation,
                    exact_coords=exact_coords,
                    edge_attr_names=edge_attr_names,
                    node_feature_names=node_feature_names,
                    rebuild_visibility=rebuild_visibility,
                )
            except EmptyExamError:
                removed = int(remove_mask.sum().item())
                prepared.append(
                    PreparedCoalitionState(state, regions, None, removed, None, "empty_exam")
                )
                continue
        else:
            deletion = CascadingNodeDeletionResult(inputs, 0, 0)
        empty_windows = empty_readout_window_fraction(
            deletion.inputs["node_rpeak_t"],
            deletion.inputs["subgraph_node_batch"],
            int(deletion.inputs["subgraph_lead"].shape[0]),
        )
        prepared.append(
            PreparedCoalitionState(
                state=state,
                regions=regions,
                deletion=deletion,
                removed_nodes=deletion.removed_nodes,
                empty_window_fractions=dict(empty_windows),
            )
        )
    return tuple(prepared)


def score_eight_state_deletions(
    model: LynxECGModel,
    prepared: Sequence[PreparedCoalitionState],
    *,
    target_classes: tuple[int, ...],
    target_exam: int = 0,
) -> dict[int, CoalitionEvaluation]:
    """Score pre-built eight-state deletions with ``model``."""
    if not target_classes or len(set(target_classes)) != len(target_classes):
        raise ValueError("target_classes must be non-empty and unique")
    states_by_class: dict[int, list[CoalitionStateScore]] = {c: [] for c in target_classes}
    for item in prepared:
        if item.deletion is None:
            for states in states_by_class.values():
                states.append(
                    CoalitionStateScore(
                        item.state, item.regions, None, item.removed_nodes, None, item.failure
                    )
                )
            continue
        scores = target_scores(
            model, item.deletion.inputs, target_classes=target_classes, target_exam=target_exam
        )
        for target_class, score in scores.items():
            finite = math.isfinite(score.logit) and math.isfinite(score.probability)
            states_by_class[target_class].append(
                CoalitionStateScore(
                    state=item.state,
                    regions=item.regions,
                    score=score if finite else None,
                    removed_nodes=item.removed_nodes,
                    removed_subgraphs=item.deletion.removed_subgraphs,
                    failure=None if finite else "non_finite_score",
                    empty_window_fractions=(
                        None
                        if item.empty_window_fractions is None
                        else dict(item.empty_window_fractions)
                    ),
                )
            )
    return {c: CoalitionEvaluation(states=tuple(s)) for c, s in states_by_class.items()}


def evaluate_eight_state_coalitions_multiclass(
    model: LynxECGModel,
    inputs: dict[str, Any],
    masks: RegionNodeMasks,
    *,
    target_classes: tuple[int, ...],
    target_exam: int = 0,
    representation: SubgraphRepresentationConfig | None = None,
    exact_coords: tuple[np.ndarray, np.ndarray] | None = None,
    edge_attr_names: Sequence[str] = ("delta_t", "delta_y"),
    node_feature_names: Sequence[str] = (),
    rebuild_visibility: bool = True,
) -> dict[int, CoalitionEvaluation]:
    """Score all eight PR/QRS/T deletion states for every class in ``target_classes``.

    Each defined state records the fraction of surviving beats whose regional
    readout windows are empty (:func:`explain.occlusion.empty_readout_window_fraction`).
    ``rebuild_visibility=False`` keeps induced stored edges (no Dual-NVG rebuild).
    """
    if not target_classes or len(set(target_classes)) != len(target_classes):
        raise ValueError("target_classes must be non-empty and unique")
    prepared = prepare_eight_state_deletions(
        inputs,
        masks,
        representation=representation,
        exact_coords=exact_coords,
        edge_attr_names=edge_attr_names,
        node_feature_names=node_feature_names,
        rebuild_visibility=rebuild_visibility,
    )
    return score_eight_state_deletions(
        model, prepared, target_classes=target_classes, target_exam=target_exam
    )


def evaluate_eight_state_coalitions(
    model: LynxECGModel,
    inputs: dict[str, Any],
    masks: RegionNodeMasks,
    *,
    target_class: int,
    target_exam: int = 0,
    representation: SubgraphRepresentationConfig | None = None,
    exact_coords: tuple[np.ndarray, np.ndarray] | None = None,
    edge_attr_names: Sequence[str] = ("delta_t", "delta_y"),
    node_feature_names: Sequence[str] = (),
    rebuild_visibility: bool = True,
) -> CoalitionEvaluation:
    return evaluate_eight_state_coalitions_multiclass(
        model,
        inputs,
        masks,
        target_classes=(target_class,),
        target_exam=target_exam,
        representation=representation,
        exact_coords=exact_coords,
        edge_attr_names=edge_attr_names,
        node_feature_names=node_feature_names,
        rebuild_visibility=rebuild_visibility,
    )[target_class]


def _checked_scores(values: Mapping[str, float]) -> dict[str, float]:
    expected = set(EIGHT_STATE_ORDER)
    missing = expected - values.keys()
    extra = values.keys() - expected
    if missing or extra:
        parts = []
        if missing:
            parts.append(f"missing states: {', '.join(sorted(missing))}")
        if extra:
            parts.append(f"unexpected states: {', '.join(sorted(extra))}")
        raise ValueError("; ".join(parts))
    score = {state: float(values[state]) for state in EIGHT_STATE_ORDER}
    if any(not math.isfinite(value) for value in score.values()):
        raise ValueError("all eight coalition scores must be finite")
    return score


def exact_regional_shapley(values: Mapping[str, float]) -> ExactRegionalShapley:
    """Allocate an exact eight-state PR-QRS-T deletion game."""
    score = _checked_scores(values)

    def marginal(region: str, context: frozenset[str]) -> float:
        return score[_STATE_BY_REGIONS[context]] - score[_STATE_BY_REGIONS[context | {region}]]

    contributions: dict[str, float] = {}
    for region in REGION_ORDER:
        other = [candidate for candidate in REGION_ORDER if candidate != region]
        contributions[region] = (
            2.0 * marginal(region, frozenset())
            + marginal(region, frozenset({other[0]}))
            + marginal(region, frozenset({other[1]}))
            + 2.0 * marginal(region, frozenset(other))
        ) / 6.0

    interactions: dict[str, float] = {}
    for pair in REGION_PAIR_STATE_ORDER:
        first, second = pair.split("+")
        third = next(region for region in REGION_ORDER if region not in {first, second})
        without_third = marginal(first, frozenset({second})) - marginal(first, frozenset())
        with_third = marginal(first, frozenset({second, third})) - marginal(
            first, frozenset({third})
        )
        interactions[pair] = (without_third + with_third) / 2.0

    joint_drop = score["intact"] - score["pr+qrs+t"]
    allocated = sum(contributions.values())
    if not math.isclose(allocated, joint_drop, rel_tol=1e-10, abs_tol=1e-12):
        raise ArithmeticError("regional Shapley efficiency check failed")
    return ExactRegionalShapley(
        contributions=contributions,
        joint_drop=joint_drop,
        efficiency_error=allocated - joint_drop,
        pair_interactions=interactions,
    )


def factorial_effects(values: Mapping[str, float]) -> FactorialEffects:
    """Decompose eight PR-QRS-T states into seven orthogonal factorial effects."""
    scores = _checked_scores(values)
    effects: dict[str, float] = {}
    for term in FACTORIAL_TERM_ORDER:
        regions = term.split("*")
        contrast = 0.0
        for state, score in scores.items():
            deleted = EIGHT_STATE_REGIONS[state]
            sign = math.prod(-1.0 if region in deleted else 1.0 for region in regions)
            contrast += sign * score
        effects[term] = contrast / 4.0
    return FactorialEffects(grand_mean=sum(scores.values()) / 8.0, effects=effects)
