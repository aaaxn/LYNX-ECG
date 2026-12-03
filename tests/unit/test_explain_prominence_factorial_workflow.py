from __future__ import annotations

import math

import pytest

from explain.coalition import EIGHT_STATE_ORDER, EIGHT_STATE_REGIONS, FACTORIAL_TERM_ORDER
from explain.coalition_workflow import CoalitionStateModel
from explain.common_support import PROMINENCE_SUPPORT_METHOD_ORDER, RegionDefinitionMethod
from explain.factorial_aggregation import build_factorial_method_result
from explain.prominence_factorial_workflow import (
    ProminenceFactorialClassResult,
    ProminenceFactorialExamResult,
    ProminenceFactorialSeedRun,
    build_prominence_factorial_report,
)

pytestmark = pytest.mark.unit


def _states(effects: dict[str, float]) -> list[CoalitionStateModel]:
    states: list[CoalitionStateModel] = []
    for state in EIGHT_STATE_ORDER:
        deleted = set() if state == "intact" else set(state.split("+"))
        signs = {region: (-1.0 if region in deleted else 1.0) for region in ("pr", "qrs", "t")}
        logit = sum(
            (effect / 2.0) * math.prod(signs[region] for region in term.split("*"))
            for term, effect in effects.items()
        )
        states.append(
            CoalitionStateModel(
                state=state,
                deleted_regions=list(EIGHT_STATE_REGIONS[state]),
                probability=1.0 / (1.0 + math.exp(-logit)),
                logit=logit,
                removed_nodes=len(deleted),
                removed_subgraphs=0,
                failure=None,
            )
        )
    return states


def _run(seed: int) -> ProminenceFactorialSeedRun:
    exams: list[ProminenceFactorialExamResult] = []
    for exam_index in (0, 1):
        methods = []
        for method_index, method in enumerate(PROMINENCE_SUPPORT_METHOD_ORDER):
            pr = 3.0 + exam_index + seed / 10.0 + method_index
            effects = {term: 0.1 for term in FACTORIAL_TERM_ORDER}
            effects.update({"pr": pr, "qrs": pr + 2.0, "t": pr - 1.0})
            methods.append(build_factorial_method_result(method, _states(effects)))
        exams.append(
            ProminenceFactorialExamResult(
                exam_index=exam_index,
                exam_id=str(exam_index),
                graph_indices=[exam_index, exam_index + 10],
                prominence_graph_indices=[exam_index],
                prominence_support_rate=0.5,
                methods=methods,
            )
        )
    return ProminenceFactorialSeedRun(
        seed=seed,
        checkpoint_path=f"/checkpoints/s{seed}.pt",
        selected_prominence_candidate="selected",
        classes=[
            ProminenceFactorialClassResult(
                class_name="1dAVb",
                class_index=0,
                n_positive_exams=2,
                n_zero_prominence_support_exams=0,
                n_not_evaluated_exams=0,
                exams=exams,
            )
        ],
    )


def test_prominence_factorial_exam_rejects_any_incomplete_eight_state_game() -> None:
    complete_states = _states({term: 0.1 for term in FACTORIAL_TERM_ORDER})
    failed_state = complete_states[-1].model_copy(
        update={
            "probability": None,
            "logit": None,
            "failure": "non_finite_score",
        }
    )
    incomplete_states = [*complete_states[:-1], failed_state]
    methods = [
        build_factorial_method_result(
            method,
            incomplete_states if method is RegionDefinitionMethod.PROMINENCE else complete_states,
        )
        for method in PROMINENCE_SUPPORT_METHOD_ORDER
    ]

    with pytest.raises(ValueError, match="finite eight-state games"):
        ProminenceFactorialExamResult(
            exam_index=0,
            exam_id="0",
            graph_indices=[0],
            prominence_graph_indices=[0],
            prominence_support_rate=1.0,
            methods=methods,
        )


def test_prominence_factorial_segment_contrast_recovers_the_main_effect_difference() -> None:
    report = build_prominence_factorial_report(
        [_run(seed) for seed in (1, 2, 3)],
        bootstrap_seed=0,
        bootstrap_resamples=100,
    )
    contrast = next(
        contrast
        for contrast in report.segment_main_effect_contrasts
        if contrast.support_view == "nonzero_prominence_support"
        and contrast.method is RegionDefinitionMethod.PROMINENCE
        and contrast.scale == "logit"
        and (contrast.segment_a, contrast.segment_b) == ("pr", "qrs")
    )

    assert contrast.n_exams == 2
    assert contrast.mean_difference_a_minus_b == pytest.approx(-2.0)
    assert contrast.bootstrap_mean_difference_ci_low == pytest.approx(-2.0)
    assert contrast.bootstrap_mean_difference_ci_high == pytest.approx(-2.0)
    assert contrast.minimum_symmetric_equivalence_margin == pytest.approx(2.0)
