from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any, Literal, Self

import h5py
import numpy as np
from pydantic import BaseModel, ConfigDict, model_validator

from dataset.loaders import CODE_6CLASS_LABEL_NAMES
from dataset.raw_signal import load_preprocessed_exam_signal
from dataset.schema import require_dataset_contract
from ecg_artifact_io import staged_artifact
from explain.delineation import (
    BeatDelineation,
    LeadDelineation,
    delineate_lead,
)
from explain.delineation_qc import (
    DelineationQCConfig,
    DelineationRecord,
    FiducialSamples,
    QCSummary,
    ReviewSampleItem,
    build_qc_summary,
    select_review_sample,
)
from explain.ecg_taxonomy import MORPHOLOGY_CLASSES, DurationName, ECGRegion
from training.hdf5_meta import DatasetFingerprint, read_hdf5_meta

ALL_EXAM_COHORT_KEYS = (
    "1dAVb/positive",
    "1dAVb/target_negative",
    "RBBB/positive",
    "RBBB/target_negative",
    "LBBB/positive",
    "LBBB/target_negative",
    "six_class_negative",
)
ExamScope = Literal["morphology_positive", "label_positive", "all_exams"]


class LabelDefinedCohorts(BaseModel):
    """Full-dataset label-only cohorts needed by target-control analyses."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    positive_by_target: dict[str, list[int]]
    target_negative_by_target: dict[str, list[int]]
    six_class_negative: list[int]

    @model_validator(mode="after")
    def _canonical_membership(self) -> Self:
        expected_targets = set(MORPHOLOGY_CLASSES)
        if (
            set(self.positive_by_target) != expected_targets
            or set(self.target_negative_by_target) != expected_targets
        ):
            raise ValueError("label-defined cohorts require all morphology targets")
        for indices in (
            *self.positive_by_target.values(),
            *self.target_negative_by_target.values(),
            self.six_class_negative,
        ):
            if not indices:
                raise ValueError("label-defined control cohorts must not be empty")
            if indices != sorted(indices) or len(indices) != len(set(indices)):
                raise ValueError("label-defined cohort indices must be sorted and unique")
            if any(index < 0 for index in indices):
                raise ValueError("label-defined cohort indices must be non-negative")
        six_negative = set(self.six_class_negative)
        for target in MORPHOLOGY_CLASSES:
            positive = set(self.positive_by_target[target])
            negative = set(self.target_negative_by_target[target])
            if positive & negative:
                raise ValueError("target positive and negative cohorts must be disjoint")
            if not six_negative <= negative:
                raise ValueError("six-class-negative must be a subset of every target-negative")
        return self


class DelineationDataset(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    path: str
    fingerprint: DatasetFingerprint
    sampling_rate: int
    graph_leads: list[int]
    total_exams: int
    total_graphs: int
    morphology_positive_exam_indices: list[int]
    analyzed_exam_indices: list[int]
    label_defined_cohorts: LabelDefinedCohorts | None

    @model_validator(mode="after")
    def _consistent_indices(self) -> Self:
        if self.total_exams <= 0 or self.total_graphs <= 0:
            raise ValueError("delineation dataset must contain exams and graphs")
        for name in ("morphology_positive_exam_indices", "analyzed_exam_indices"):
            indices = getattr(self, name)
            if indices != sorted(indices) or len(indices) != len(set(indices)):
                raise ValueError(f"{name} must be sorted and unique")
            if any(index < 0 or index >= self.total_exams for index in indices):
                raise ValueError(f"{name} contains an exam outside the dataset")
        cohorts = self.label_defined_cohorts
        if cohorts is not None:
            expected = set(range(self.total_exams))
            for target in MORPHOLOGY_CLASSES:
                if (
                    set(cohorts.positive_by_target[target])
                    | set(cohorts.target_negative_by_target[target])
                    != expected
                ):
                    raise ValueError("target label cohorts must partition every dataset exam")
            if any(index >= self.total_exams for index in cohorts.six_class_negative):
                raise ValueError("six-class-negative contains an exam outside the dataset")
        return self


class DelineationQCReport(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    exam_scope: ExamScope
    dataset: DelineationDataset
    config: DelineationQCConfig
    records: list[DelineationRecord]
    summary: QCSummary
    cohort_summaries: dict[str, QCSummary | None]
    review_sample: list[ReviewSampleItem]

    @model_validator(mode="after")
    def _consistent_scope(self) -> Self:
        if self.exam_scope == "morphology_positive":
            if self.dataset.analyzed_exam_indices != self.dataset.morphology_positive_exam_indices:
                raise ValueError("morphology-positive scope must analyze exactly that cohort")
            if self.dataset.label_defined_cohorts is not None:
                raise ValueError("morphology-positive scope must not bind control cohorts")
            if self.cohort_summaries:
                raise ValueError("label-defined control summaries require all-exam scope")
        elif self.exam_scope == "label_positive":
            analyzed = set(self.dataset.analyzed_exam_indices)
            if not set(self.dataset.morphology_positive_exam_indices) <= analyzed:
                raise ValueError("label-positive scope must include every morphology positive")
            if self.dataset.label_defined_cohorts is not None:
                raise ValueError("label-positive scope must not bind control cohorts")
            if self.cohort_summaries:
                raise ValueError("label-defined control summaries require all-exam scope")
        else:
            if self.dataset.analyzed_exam_indices != list(range(self.dataset.total_exams)):
                raise ValueError("all-exam scope must analyze every dataset exam")
            if self.dataset.label_defined_cohorts is None:
                raise ValueError("all-exam scope requires label-defined cohorts")
            if list(self.cohort_summaries) != list(ALL_EXAM_COHORT_KEYS):
                raise ValueError("all-exam cohort summaries require canonical key order")
        return self


@dataclasses.dataclass(frozen=True)
class _DelineationCollection:
    records: list[DelineationRecord]
    dataset: DelineationDataset


def load_delineation_qc_config(path: Path) -> DelineationQCConfig:
    try:
        return DelineationQCConfig.model_validate_json(path.read_text())
    except (OSError, ValueError) as exc:
        raise ValueError(f"{path}: invalid delineation QC config: {exc}") from exc


def write_delineation_qc_report(
    path: Path,
    report: DelineationQCReport,
    *,
    overwrite: bool = False,
) -> None:
    """Atomically publish one report."""
    with staged_artifact(path, overwrite=overwrite) as staged:
        staged.write_text(report.model_dump_json(indent=2) + "\n")


def load_delineation_qc_report(path: Path) -> DelineationQCReport:
    try:
        return DelineationQCReport.model_validate_json(path.read_text())
    except (OSError, ValueError) as exc:
        raise ValueError(f"{path}: invalid delineation QC report: {exc}") from exc


def _positive_exam_indices(
    labels: np.ndarray,
    class_names: list[str],
) -> tuple[list[int], dict[int, list[str]]]:
    missing = [name for name in MORPHOLOGY_CLASSES if name not in class_names]
    if missing:
        raise ValueError(f"dataset is missing morphology classes {missing}")
    class_indices = {name: class_names.index(name) for name in MORPHOLOGY_CLASSES}
    positive_classes: dict[int, list[str]] = {}
    for exam_idx in range(labels.shape[0]):
        names = [name for name, index in class_indices.items() if labels[exam_idx, index] == 1]
        if names:
            positive_classes[exam_idx] = names
    return sorted(positive_classes), positive_classes


def _label_positive_exam_indices(labels: np.ndarray, class_names: list[str]) -> list[int]:
    """Exams positive for at least one of the six CODE labels, rhythm labels included."""
    if tuple(class_names) != CODE_6CLASS_LABEL_NAMES:
        raise ValueError("label-positive delineation requires the canonical CODE six-class order")
    return np.flatnonzero(labels.any(axis=1)).tolist()


def _label_defined_cohorts(
    labels: np.ndarray,
    class_names: list[str],
) -> LabelDefinedCohorts:
    if tuple(class_names) != CODE_6CLASS_LABEL_NAMES:
        raise ValueError("all-exam delineation requires the canonical CODE six-class order")
    if (
        labels.ndim != 2
        or labels.shape[1] != len(CODE_6CLASS_LABEL_NAMES)
        or not np.isin(labels, (0, 1)).all()
    ):
        raise ValueError("all-exam delineation requires binary canonical CODE labels")
    return LabelDefinedCohorts(
        positive_by_target={
            target: np.flatnonzero(labels[:, class_names.index(target)] == 1).tolist()
            for target in MORPHOLOGY_CLASSES
        },
        target_negative_by_target={
            target: np.flatnonzero(labels[:, class_names.index(target)] == 0).tolist()
            for target in MORPHOLOGY_CLASSES
        },
        six_class_negative=np.flatnonzero(np.all(labels == 0, axis=1)).tolist(),
    )


def _duration_flags(
    durations_ms: dict[DurationName, float],
    config: DelineationQCConfig,
) -> list[DurationName]:
    flags: list[DurationName] = []
    for name in ECGRegion:
        if name not in durations_ms:
            continue
        bounds = config.duration_flag_ranges_ms[name]
        value = durations_ms[name]
        if value < bounds.minimum or value > bounds.maximum:
            flags.append(name)
    return flags


def _available_region_durations_ms(
    beat: BeatDelineation, *, sampling_rate: int
) -> dict[DurationName, float]:
    """Durations for each available region; availability guarantees the bounds."""
    scale = 1000.0 / sampling_rate
    landmarks = beat.landmarks
    bounds_by_region: dict[ECGRegion, tuple[int | None, int | None]] = {
        ECGRegion.PR: (landmarks.p_onset_sample, landmarks.qrs_onset_sample),
        ECGRegion.QRS: (landmarks.qrs_onset_sample, landmarks.qrs_offset_sample),
        ECGRegion.T: (landmarks.t_onset_sample, landmarks.t_offset_sample),
    }
    durations: dict[DurationName, float] = {}
    for region, available in beat.available_regions.items():
        if not available:
            continue
        start, end = bounds_by_region[region]
        assert start is not None and end is not None
        durations[region] = (end - start) * scale
    return durations


def _records_for_lead(
    result: LeadDelineation,
    *,
    graph_indices: np.ndarray,
    exam_idx: int,
    exam_id: str,
    positive_classes: list[str],
    graph_beat_index: np.ndarray,
    graph_start_sample: np.ndarray,
    graph_end_sample: np.ndarray,
    graph_boundary_type: np.ndarray,
    graph_lead: np.ndarray,
    config: DelineationQCConfig,
) -> list[DelineationRecord]:
    if len(graph_indices) != len(result.beats):
        raise ValueError("graph indices and lead delineation beats are not aligned")
    records: list[DelineationRecord] = []
    for graph_idx_raw, beat in zip(graph_indices, result.beats, strict=True):
        graph_idx = int(graph_idx_raw)
        fiducials = FiducialSamples.model_validate(dataclasses.asdict(beat.landmarks))
        durations = _available_region_durations_ms(beat, sampling_rate=result.sampling_rate)
        flags = _duration_flags(durations, config)
        available = beat.available_regions
        records.append(
            DelineationRecord(
                graph_idx=graph_idx,
                exam_idx=exam_idx,
                exam_id=exam_id,
                positive_classes=list(positive_classes),
                lead=int(graph_lead[graph_idx]),
                beat_index=int(graph_beat_index[graph_idx]),
                start_sample=int(graph_start_sample[graph_idx]),
                end_sample=int(graph_end_sample[graph_idx]),
                boundary_type=int(graph_boundary_type[graph_idx]),
                r_peak_sample=beat.r_peak_sample,
                polarity=result.polarity,
                polarity_corrected=result.polarity_corrected,
                complete=beat.complete,
                available_regions=[region for region in ECGRegion if available[region]],
                reasons=list(beat.reasons),
                fiducials=fiducials,
                durations_ms=durations,
                suspicious_duration_flags=flags,
                warning_messages=list(result.warning_messages),
                error_detail=result.error_detail,
            )
        )
    return records


def collect_delineation_records(
    dataset_path: Path,
    config: DelineationQCConfig,
    *,
    exam_scope: ExamScope = "morphology_positive",
    show_progress: bool = False,
) -> _DelineationCollection:
    """Run the selected Prominence delineator over the selected exam scope.

    Signals come only from :func:`load_preprocessed_exam_signal`; R anchors come
    only from ``graph_r_peak_sample``. The function reads labels but no model,
    checkpoint, prediction, probability, or Shapley artifact.
    """
    dataset_path = dataset_path.resolve()
    with h5py.File(dataset_path, "r") as h5:
        dataset_config = require_dataset_contract(h5, dataset_path)
        if dataset_config.dataset_source not in ("codetest", "ptbxl"):
            raise ValueError(
                "delineation QC is defined only for CODE-Test and PTB-XL, got "
                f"{dataset_config.dataset_source!r}"
            )
        class_names = [str(name) for name in h5.attrs["exam_label_names"]]
        labels = np.asarray(h5["exam_labels"][:], dtype=np.uint8)
        positive_exams, classes_by_exam = _positive_exam_indices(labels, class_names)
        if exam_scope == "all_exams":
            analyzed_exams = list(range(labels.shape[0]))
            label_defined_cohorts = _label_defined_cohorts(labels, class_names)
        elif exam_scope == "label_positive":
            analyzed_exams = _label_positive_exam_indices(labels, class_names)
            label_defined_cohorts = None
        elif exam_scope == "morphology_positive":
            analyzed_exams = positive_exams
            label_defined_cohorts = None
        else:
            raise ValueError(f"unsupported exam_scope {exam_scope!r}")

        graph_exam = np.asarray(h5["graph_exam_index"][:], dtype=np.int64)
        graph_lead = np.asarray(h5["graph_lead"][:], dtype=np.int64)
        graph_beat = np.asarray(h5["graph_beat_index"][:], dtype=np.int64)
        graph_start = np.asarray(h5["graph_start_sample"][:], dtype=np.int64)
        graph_end = np.asarray(h5["graph_end_sample"][:], dtype=np.int64)
        graph_rpeak = np.asarray(h5["graph_r_peak_sample"][:], dtype=np.int64)
        graph_boundary = np.asarray(h5["graph_boundary_type"][:], dtype=np.int64)
        graph_polarity = np.asarray(h5["graph_rpeak_polarity"][:], dtype=np.int64)
        graph_leads = [int(lead) for lead in h5.attrs["graph_leads"]]
        sampling_rate = int(h5.attrs["sampling_rate"])

        iterable: Any = analyzed_exams
        if show_progress:
            from tqdm import tqdm

            iterable = tqdm(analyzed_exams, desc="delineation QC", unit="exam")

        records: list[DelineationRecord] = []
        for exam_idx in iterable:
            exam_signal = load_preprocessed_exam_signal(h5, exam_idx)
            if exam_signal.sampling_rate != sampling_rate:
                raise ValueError(
                    f"exam {exam_idx}: reconstructed signal rate "
                    f"{exam_signal.sampling_rate} != graph rate {sampling_rate}"
                )
            graph_lo = int(np.searchsorted(graph_exam, exam_idx, side="left"))
            graph_hi = int(np.searchsorted(graph_exam, exam_idx, side="right"))
            exam_graph_indices = np.arange(graph_lo, graph_hi, dtype=np.int64)
            exam_id = str(exam_signal.exam_id)

            for lead in sorted(np.unique(graph_lead[exam_graph_indices])):
                lead_graph_indices = exam_graph_indices[graph_lead[exam_graph_indices] == lead]
                order = np.argsort(graph_rpeak[lead_graph_indices], kind="stable")
                lead_graph_indices = lead_graph_indices[order]
                r_peaks = graph_rpeak[lead_graph_indices]
                polarities = np.unique(graph_polarity[lead_graph_indices])
                if polarities.size != 1 or int(polarities[0]) not in (-1, 1):
                    raise ValueError(
                        f"exam {exam_idx} lead {int(lead)} has inconsistent stored "
                        f"QRS polarities {polarities.tolist()}"
                    )
                polarity = int(polarities[0])
                signal = exam_signal.signal[int(lead)]

                prominence = delineate_lead(
                    signal,
                    r_peak_samples=r_peaks,
                    sampling_rate=sampling_rate,
                    polarity=polarity,
                    prominence_kwargs=config.prominence.model_dump(),
                )
                records.extend(
                    _records_for_lead(
                        prominence,
                        graph_indices=lead_graph_indices,
                        exam_idx=exam_idx,
                        exam_id=exam_id,
                        positive_classes=classes_by_exam.get(exam_idx, []),
                        graph_beat_index=graph_beat,
                        graph_start_sample=graph_start,
                        graph_end_sample=graph_end,
                        graph_boundary_type=graph_boundary,
                        graph_lead=graph_lead,
                        config=config,
                    )
                )

        meta = read_hdf5_meta(dataset_path)
        dataset = DelineationDataset(
            path=str(dataset_path),
            fingerprint=meta.fingerprint,
            sampling_rate=int(h5.attrs["sampling_rate"]),
            graph_leads=graph_leads,
            total_exams=meta.total_exams,
            total_graphs=meta.total_graphs,
            morphology_positive_exam_indices=positive_exams,
            analyzed_exam_indices=analyzed_exams,
            label_defined_cohorts=label_defined_cohorts,
        )
        return _DelineationCollection(records=records, dataset=dataset)


def _cohort_exam_indices(cohorts: LabelDefinedCohorts) -> dict[str, set[int]]:
    result: dict[str, set[int]] = {}
    for target in MORPHOLOGY_CLASSES:
        result[f"{target}/positive"] = set(cohorts.positive_by_target[target])
        result[f"{target}/target_negative"] = set(cohorts.target_negative_by_target[target])
    result["six_class_negative"] = set(cohorts.six_class_negative)
    return result


def _cohort_summaries(
    records: list[DelineationRecord],
    cohorts: LabelDefinedCohorts | None,
) -> dict[str, QCSummary | None]:
    if cohorts is None:
        return {}
    summaries: dict[str, QCSummary | None] = {}
    for key, exam_indices in _cohort_exam_indices(cohorts).items():
        cohort_records = [record for record in records if record.exam_idx in exam_indices]
        summaries[key] = build_qc_summary(cohort_records) if cohort_records else None
    return summaries


def _assemble_delineation_qc_report(
    config: DelineationQCConfig,
    collection: _DelineationCollection,
    *,
    exam_scope: ExamScope = "morphology_positive",
) -> DelineationQCReport:
    records = collection.records
    review_sample = select_review_sample(
        records,
        class_order=MORPHOLOGY_CLASSES,
        required_leads=tuple(collection.dataset.graph_leads),
        exams_per_class=config.review_sample.exams_per_class,
        beats_per_exam=config.review_sample.beats_per_exam,
    )
    return DelineationQCReport(
        exam_scope=exam_scope,
        dataset=collection.dataset,
        config=config,
        records=records,
        summary=build_qc_summary(records),
        cohort_summaries=_cohort_summaries(
            records,
            collection.dataset.label_defined_cohorts,
        ),
        review_sample=review_sample,
    )


def build_delineation_qc_report(
    dataset_path: Path,
    config: DelineationQCConfig,
    *,
    exam_scope: ExamScope = "morphology_positive",
    show_progress: bool = False,
) -> DelineationQCReport:
    collection = collect_delineation_records(
        dataset_path.resolve(),
        config,
        exam_scope=exam_scope,
        show_progress=show_progress,
    )
    return _assemble_delineation_qc_report(config, collection, exam_scope=exam_scope)
