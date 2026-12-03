"""QC/report contracts for model-output-blind morphology delineation."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from explain.delineation import DelineationFailureReason
from explain.delineation_qc import (
    DelineationQCConfig,
    DelineationRecord,
    build_qc_summary,
    select_review_sample,
)
from explain.ecg_taxonomy import ECGRegion

pytestmark = pytest.mark.unit


def _config_payload() -> dict:
    return {
        "prominence": {
            "max_qrs_interval": 250,
            "max_pr_interval": 500,
            "max_r_rise_time": 200,
            "typical_st_segment": 150,
            "max_p_basepoint_interval": 100,
            "max_r_basepoint_interval": 250,
            "max_t_basepoint_interval": 200,
        },
        "selected_prominence_candidate": "pathology_permissive",
        "selection_rationale": "Selected from delineation-only coverage and duration QC.",
        "duration_flag_ranges_ms": {
            "pr": {"minimum": 60.0, "maximum": 600.0},
            "qrs": {"minimum": 30.0, "maximum": 300.0},
            "t": {"minimum": 40.0, "maximum": 500.0},
        },
        "review_sample": {"exams_per_class": 1, "beats_per_exam": 2},
    }


def _record(
    graph_idx: int,
    *,
    complete: bool,
    exam_idx: int = 0,
    classes: tuple[str, ...] = ("1dAVb",),
    lead: int = 0,
    beat_index: int = 0,
    polarity: int = 1,
    suspicious_duration_flags: tuple[str, ...] = (),
) -> DelineationRecord:
    if complete:
        fiducials = {
            "p_onset_sample": 10,
            "qrs_onset_sample": 20,
            "qrs_offset_sample": 30,
            "t_onset_sample": 40,
            "t_offset_sample": 60,
        }
        available_regions = [ECGRegion.PR, ECGRegion.QRS, ECGRegion.T]
        durations_ms = {"pr": 100.0, "qrs": 100.0, "t": 200.0}
    else:
        fiducials = {
            "p_onset_sample": None,
            "qrs_onset_sample": 20,
            "qrs_offset_sample": 30,
            "t_onset_sample": 40,
            "t_offset_sample": 60,
        }
        available_regions = [ECGRegion.QRS, ECGRegion.T]
        durations_ms = {"qrs": 100.0, "t": 200.0}
    return DelineationRecord(
        graph_idx=graph_idx,
        exam_idx=exam_idx,
        exam_id=f"E{exam_idx}",
        positive_classes=list(classes),
        lead=lead,
        beat_index=beat_index,
        start_sample=0,
        end_sample=99,
        boundary_type=0,
        r_peak_sample=25,
        polarity=polarity,
        polarity_corrected=polarity == -1,
        complete=complete,
        available_regions=available_regions,
        reasons=[] if complete else [DelineationFailureReason.MISSING_P_ONSET],
        fiducials=fiducials,
        durations_ms=durations_ms,
        suspicious_duration_flags=list(suspicious_duration_flags),
        warning_messages=[],
        error_detail=None,
    )


def test_delineation_qc_config_is_strict_and_requires_selected_candidate():
    config = DelineationQCConfig.model_validate(_config_payload())

    assert config.prominence.max_pr_interval == 500

    missing = _config_payload()
    missing["selected_prominence_candidate"] = ""
    with pytest.raises(ValidationError, match="selected_prominence_candidate"):
        DelineationQCConfig.model_validate(missing)


def test_delineation_record_allows_no_positive_morphology_and_rejects_duplicates():
    negative = _record(
        0,
        complete=True,
        classes=(),
    )
    assert negative.positive_classes == []

    duplicate = negative.model_dump()
    duplicate["positive_classes"] = ["RBBB", "RBBB"]
    with pytest.raises(ValidationError, match="duplicates"):
        DelineationRecord.model_validate(duplicate)

    duplicate_flags = negative.model_dump()
    duplicate_flags["suspicious_duration_flags"] = ["qrs", "qrs"]
    with pytest.raises(ValidationError, match=r"suspicious_duration_flags.*duplicates"):
        DelineationRecord.model_validate(duplicate_flags)


def test_delineation_record_rejects_unordered_complete_fiducials():
    payload = _record(
        0,
        complete=True,
    ).model_dump()
    payload["fiducials"]["qrs_offset_sample"] = payload["r_peak_sample"]

    with pytest.raises(ValidationError, match="available_regions must match the fiducials"):
        DelineationRecord.model_validate(payload)


def test_qc_summary_reports_failures_durations_and_all_required_dimensions():
    records = [
        _record(
            0,
            complete=True,
            suspicious_duration_flags=("pr", "t"),
        ),
        _record(
            1,
            complete=False,
            lead=1,
            beat_index=1,
            polarity=-1,
        ),
    ]

    summary = build_qc_summary(records)

    assert summary.overall.n_units == 2
    assert summary.overall.n_complete == 1
    assert summary.overall.completeness_rate == 0.5
    assert summary.overall.failure_reason_counts == {"missing_p_onset": 1}
    assert summary.overall.suspicious_duration_counts == {"pr": 1, "t": 1}
    assert summary.overall.n_suspicious_duration_units == 1
    assert summary.overall.durations_ms["qrs"].median == 100.0
    assert set(summary.by_class) == {"1dAVb"}
    assert set(summary.by_exam) == {"0"}
    assert set(summary.by_lead) == {"0", "1"}
    assert set(summary.by_beat_index) == {"0", "1"}
    assert set(summary.by_polarity) == {"-1", "1"}

    tampered = summary.overall.model_dump()
    tampered["n_suspicious_duration_units"] = 0
    with pytest.raises(ValidationError, match="largest per-duration count"):
        type(summary.overall).model_validate(tampered)


def test_review_sample_is_deterministic_and_deduplicates_multilabel_exams():
    records: list[DelineationRecord] = []
    graph_idx = 0
    exam_classes = {
        0: ("1dAVb", "RBBB"),
        1: ("1dAVb",),
        2: ("RBBB",),
        3: ("LBBB",),
    }
    for exam_idx, classes in exam_classes.items():
        for beat_index in (0, 1, 2):
            for lead in (0, 1):
                records.append(
                    _record(
                        graph_idx,
                        complete=True,
                        exam_idx=exam_idx,
                        classes=classes,
                        lead=lead,
                        beat_index=beat_index,
                    )
                )
                graph_idx += 1

    selected = select_review_sample(
        records,
        class_order=("1dAVb", "RBBB", "LBBB"),
        required_leads=(0, 1),
        exams_per_class=1,
        beats_per_exam=2,
    )

    assert [(item.class_name, item.exam_idx) for item in selected] == [
        ("1dAVb", 0),
        ("RBBB", 2),
        ("LBBB", 3),
    ]
    assert all(item.beat_indices == [0, 2] for item in selected)
