from pathlib import Path
from typing import Literal

import h5py
import numpy as np

from explain.delineation_qc import DelineationRecord
from explain.delineation_workflow import DelineationQCReport
from explain.ecg_taxonomy import MORPHOLOGY_CLASSES
from training.hdf5_meta import HDF5Meta
from training.run_summary import read_preset_snapshot_seed


def validate_seed(
    checkpoint_path: Path,
    seed: int,
    h5: h5py.File,
    meta: HDF5Meta,
    report: DelineationQCReport,
    *,
    check_fingerprint_classes: bool,
) -> tuple[Path, list[str]]:
    if seed < 0:
        raise ValueError("seed must be non-negative")
    checkpoint_path = checkpoint_path.resolve()
    training_seed = read_preset_snapshot_seed(checkpoint_path.parent / "preset.json")
    if training_seed != seed:
        raise ValueError(f"declared seed {seed} differs from training preset seed {training_seed}")
    class_names = list(meta.class_names)
    if report.dataset.fingerprint != meta.fingerprint or (
        check_fingerprint_classes and class_names != meta.fingerprint.class_names
    ):
        raise ValueError("checkpoint-compatible dataset differs from delineation QC")
    if class_names != [str(name) for name in h5.attrs["exam_label_names"]]:
        raise ValueError("HDF5 class order differs from validated dataset metadata")
    return checkpoint_path, class_names


def records_by_exam(
    h5: h5py.File,
    report: DelineationQCReport,
    class_names: list[str],
    *,
    scope: Literal["all_exams", "morphology_positive"],
) -> tuple[np.ndarray, np.ndarray, dict[int, list[DelineationRecord]]]:
    if report.exam_scope != scope:
        if scope == "all_exams":
            raise ValueError("availability Shapley requires the all-exam delineation QC")
        raise ValueError("Prominence factorial analysis requires morphology-positive QC")
    if str(Path(h5.filename).resolve()) != report.dataset.path:
        raise ValueError("open HDF5 differs from the delineation QC dataset")
    graph_exam = np.asarray(h5["graph_exam_index"][:], dtype=np.int64)
    indices = {record.graph_idx for record in report.records}
    duplicate = len(indices) != len(report.records)
    if scope == "all_exams" and (duplicate or indices != set(range(graph_exam.size))):
        raise ValueError("selected Prominence records must cover every graph unit exactly once")
    labels = np.asarray(h5["exam_labels"][:], dtype=np.int64)
    if scope == "morphology_positive":
        missing = [name for name in MORPHOLOGY_CLASSES if name not in class_names]
        if missing:
            raise ValueError(f"HDF5 is missing morphology classes {missing}")
        columns = [class_names.index(name) for name in MORPHOLOGY_CLASSES]
        positive = np.flatnonzero((labels[:, columns] == 1).any(axis=1))
        expected = set(np.flatnonzero(np.isin(graph_exam, positive)).tolist())
        if duplicate or indices != expected:
            raise ValueError(
                "selected Prominence records must cover every morphology-positive graph exactly once"
            )
        if graph_exam.size == 0 or np.any(graph_exam[1:] < graph_exam[:-1]):
            raise ValueError("graph_exam_index must be non-empty and sorted")
    grouped: dict[int, list[DelineationRecord]] = {}
    for record in report.records:
        grouped.setdefault(record.exam_idx, []).append(record)
    return graph_exam, labels, grouped
