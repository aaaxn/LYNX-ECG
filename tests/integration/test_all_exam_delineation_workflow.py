"""Model-output-blind delineation QC over every label-defined control exam."""

from __future__ import annotations

import h5py
import numpy as np
import pytest

import explain.delineation_workflow as workflow
from config.models import DatasetConfig
from dataset.hdf5_writer import DatasetWriter
from dataset.loaders import CODE_6CLASS_LABEL_NAMES
from dataset.raw_signal import ExamSignal
from dataset.records import ExamMetadata
from explain.delineation import (
    BeatDelineation,
    LeadDelineation,
    MorphologyLandmarks,
)
from explain.delineation_qc import DelineationQCConfig
from explain.delineation_workflow import (
    ALL_EXAM_COHORT_KEYS,
    build_delineation_qc_report,
    load_delineation_qc_report,
    write_delineation_qc_report,
)
from tests.fixtures.synthetic_graph_hdf5 import make_beat_graph

pytestmark = pytest.mark.integration


def _config() -> DelineationQCConfig:
    return DelineationQCConfig.model_validate(
        {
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
            "selection_rationale": "Preselected from model-output-blind technical QC.",
            "duration_flag_ranges_ms": {
                "pr": {"minimum": 60.0, "maximum": 600.0},
                "qrs": {"minimum": 30.0, "maximum": 300.0},
                "t": {"minimum": 40.0, "maximum": 500.0},
            },
            "review_sample": {"exams_per_class": 1, "beats_per_exam": 1},
        }
    )


def _dataset(path):
    config = DatasetConfig.model_validate(
        {
            "dataset_source": "codetest",
            "source_variant": "raw_400hz",
            "sampling_rate": 400,
            "graph_leads": [0, 1],
            "node_features": ["amplitude", "t_norm_beat"],
            "node_reduction": {
                "method": "pip_anchored",
                "pip_anchored": {"target_nodes": 8},
            },
            "graph": {"type": "natural"},
        }
    )
    labels = np.zeros((7, len(CODE_6CLASS_LABEL_NAMES)), dtype=np.uint8)
    labels[0, 0] = 1
    labels[1, 1] = 1
    labels[2, 2] = 1
    labels[3, 3] = 1
    labels[4, 4] = 1
    labels[5, 5] = 1
    writer = DatasetWriter(
        path,
        config=config,
        label_taxonomy="codetest_6class",
        label_names=CODE_6CLASS_LABEL_NAMES,
        created_by_version="test",
    )
    for exam_idx, label_row in enumerate(labels):
        exam_id = f"E{exam_idx}"
        writer.add_exam(
            ExamMetadata(
                exam_id=exam_id,
                patient_id=f"P{exam_idx}",
                strat_fold=exam_idx + 1,
                labels=label_row,
                label_names=CODE_6CLASS_LABEL_NAMES,
                label_taxonomy="codetest_6class",
                source_sampling_rate=400,
            ),
            [
                make_beat_graph(
                    exam_id=exam_id,
                    lead=lead,
                    beat_index=0,
                    sampling_rate=400.0,
                )
                for lead in (0, 1)
            ],
        )
    writer.finalize()
    with h5py.File(path, "r+") as h5:
        graph_exam = h5["graph_exam_index"][:]
        graph_lead = h5["graph_lead"][:]
        negative_polarity = (graph_exam == 6) & (graph_lead == 1)
        h5["graph_rpeak_polarity"][negative_polarity] = -1
    return path


def _patch_signal_and_delineator(monkeypatch):
    calls: list[tuple[int, dict | None]] = []

    def fake_signal(_h5, exam_idx: int) -> ExamSignal:
        return ExamSignal(
            exam_id=f"E{exam_idx}",
            signal=np.zeros((2, 1000), dtype=np.float32),
            sampling_rate=400,
            dataset_source="codetest",
            source_variant="raw_400hz",
        )

    def fake_delineate(
        _signal,
        *,
        r_peak_samples,
        sampling_rate,
        polarity,
        prominence_kwargs=None,
    ) -> LeadDelineation:
        calls.append((polarity, prominence_kwargs))
        beats = tuple(
            BeatDelineation(
                r_peak_sample=int(r_peak),
                landmarks=MorphologyLandmarks(
                    p_onset_sample=int(r_peak) - 100,
                    qrs_onset_sample=int(r_peak) - 50,
                    qrs_offset_sample=int(r_peak) + 50,
                    t_onset_sample=int(r_peak) + 100,
                    t_offset_sample=int(r_peak) + 200,
                ),
                reasons=(),
            )
            for r_peak in r_peak_samples
        )
        return LeadDelineation(
            sampling_rate=sampling_rate,
            polarity=polarity,
            polarity_corrected=polarity == -1,
            r_peak_samples=tuple(int(value) for value in r_peak_samples),
            beats=beats,
        )

    monkeypatch.setattr(workflow, "load_preprocessed_exam_signal", fake_signal)
    monkeypatch.setattr(workflow, "delineate_lead", fake_delineate)
    return calls


def test_all_exam_qc_round_trips_label_defined_control_cohorts(tmp_path, monkeypatch):
    dataset_path = _dataset(tmp_path / "codetest.h5")
    calls = _patch_signal_and_delineator(monkeypatch)

    report = build_delineation_qc_report(
        dataset_path,
        _config(),
        exam_scope="all_exams",
    )
    output = tmp_path / "all-exam-qc.json"
    write_delineation_qc_report(output, report)
    loaded = load_delineation_qc_report(output)

    assert loaded.exam_scope == "all_exams"
    assert loaded.dataset.analyzed_exam_indices == list(range(7))
    assert loaded.dataset.morphology_positive_exam_indices == [0, 1, 2]
    assert loaded.dataset.label_defined_cohorts is not None
    assert loaded.dataset.label_defined_cohorts.positive_by_target == {
        "1dAVb": [0],
        "RBBB": [1],
        "LBBB": [2],
    }
    assert loaded.dataset.label_defined_cohorts.target_negative_by_target == {
        "1dAVb": [1, 2, 3, 4, 5, 6],
        "RBBB": [0, 2, 3, 4, 5, 6],
        "LBBB": [0, 1, 3, 4, 5, 6],
    }
    assert loaded.dataset.label_defined_cohorts.six_class_negative == [6]
    assert {record.exam_idx for record in loaded.records} == set(range(7))
    assert all(record.positive_classes == [] for record in loaded.records if record.exam_idx >= 3)

    assert len(loaded.records) == 7 * 2
    assert list(loaded.cohort_summaries) == list(ALL_EXAM_COHORT_KEYS)
    six_class_negative = loaded.cohort_summaries["six_class_negative"]
    assert six_class_negative is not None
    assert six_class_negative.overall.n_units == 2
    assert six_class_negative.overall.n_complete == 2
    assert len(calls) == 7 * 2
    assert all(kwargs == _config().prominence.model_dump() for _, kwargs in calls)
    assert any(polarity == -1 for polarity, _ in calls)


def test_label_positive_qc_covers_rhythm_only_exams(tmp_path, monkeypatch):
    dataset_path = _dataset(tmp_path / "codetest.h5")
    _patch_signal_and_delineator(monkeypatch)

    report = build_delineation_qc_report(dataset_path, _config(), exam_scope="label_positive")
    output = tmp_path / "label-positive-qc.json"
    write_delineation_qc_report(output, report)
    loaded = load_delineation_qc_report(output)

    assert loaded.dataset.analyzed_exam_indices == [0, 1, 2, 3, 4, 5]
    assert loaded.dataset.morphology_positive_exam_indices == [0, 1, 2]
    assert loaded.dataset.label_defined_cohorts is None
    assert {record.exam_idx for record in loaded.records} == set(range(6))
