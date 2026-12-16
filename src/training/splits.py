"""Named splits of the training HDF5 and the exams a checkpoint may score.

A run selects one split by name (``TrainPreset.split``):

- ``split_paper`` and ``split_patient_free`` are file splits. A split file is
  a CSV, plain or gzip, with the columns ``exam_id`` and ``split``. Each row
  puts one exam in ``train``, ``val`` or ``test``. ``test`` rows are optional:
  they are the exams that the split holds out. An exam that the file does not
  list is not used. Other columns are not read.
- ``split_normal`` draws the exams of the training HDF5 at random, by exam, into
  80/10/10 train/val/test parts with the seed of the run. It does not consider
  patients.

The "test part" is the set of exams of the training HDF5 that a split holds out.
The "test set" is always a separate HDF5 file.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from config.vocabulary import SplitName
from training.hdf5_meta import HDF5Meta, assert_test_meta_compatible, read_hdf5_meta

if TYPE_CHECKING:
    from config.train_models import TrainPreset

SPLIT_COLUMNS = ("exam_id", "split")
SPLIT_NAMES = ("train", "val", "test")


@dataclass(frozen=True)
class SplitFile:
    """Exam IDs of the train, validation and test rows, as text.

    ``test_ids`` is empty for a file without ``test`` rows.
    """

    train_ids: np.ndarray
    val_ids: np.ndarray
    test_ids: np.ndarray


def read_split_file(path: Path | str) -> SplitFile:
    """Read and validate a split CSV. A ``.gz`` file is read as gzip.

    Raises ``ValueError`` when the columns ``exam_id`` and ``split`` are not
    both present, an exam ID is empty or repeated, a split name is not
    ``train``, ``val`` or ``test``, or ``train`` or ``val`` is empty.
    """
    path = Path(path)
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    if not set(SPLIT_COLUMNS) <= set(frame.columns):
        raise ValueError(
            f"{path}: header must hold the columns {','.join(SPLIT_COLUMNS)}, "
            f"got {','.join(map(str, frame.columns))}"
        )
    ids = frame["exam_id"]
    if (ids == "").any():
        raise ValueError(f"{path}: exam_id must not be empty")
    repeated = ids[ids.duplicated()].unique()
    if repeated.size:
        raise ValueError(
            f"{path}: {repeated.size} exam IDs appear more than once, e.g. {repeated[:5].tolist()}"
        )
    unknown = sorted(set(frame["split"]) - set(SPLIT_NAMES))
    if unknown:
        raise ValueError(f"{path}: split must be one of {SPLIT_NAMES}, got {unknown}")
    train_ids = ids[frame["split"] == "train"].to_numpy(dtype=str)
    val_ids = ids[frame["split"] == "val"].to_numpy(dtype=str)
    test_ids = ids[frame["split"] == "test"].to_numpy(dtype=str)
    if train_ids.size == 0 or val_ids.size == 0:
        raise ValueError(f"{path}: train and val must both be non-empty")
    return SplitFile(train_ids=train_ids, val_ids=val_ids, test_ids=test_ids)


def write_split_file(path: Path | str, *, train_ids: Sequence[str], val_ids: Sequence[str]) -> None:
    """Write a train/val split CSV that :func:`read_split_file` accepts."""
    frame = pd.DataFrame(
        {
            "exam_id": [*map(str, train_ids), *map(str, val_ids)],
            "split": ["train"] * len(train_ids) + ["val"] * len(val_ids),
        }
    )
    frame.to_csv(path, index=False)
    read_split_file(path)


def exam_id_order(exam_ids: np.ndarray) -> np.ndarray:
    """Return the positions of ``exam_ids`` in exam ID order.

    A shorter ID comes first, and IDs of one length sort as text, so integer IDs
    sort by value.
    """
    ids = np.asarray(exam_ids, dtype=str)
    return np.lexsort((ids, np.char.str_len(ids)))


def draw_normal_split(total_exams: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Draw the train, val and test parts of ``split_normal`` by exam.

    Val and test each get ``total_exams // 10`` exams, and train gets the rest.
    Returns sorted int64 ranks of the exams in exam ID order. The same
    ``total_exams`` and ``seed`` give the same parts.
    """
    held_out = total_exams // 10
    if held_out == 0:
        raise ValueError(f"split_normal needs at least 10 exams, got {total_exams}")
    positions = np.arange(total_exams, dtype=np.int64)
    train, rest = train_test_split(positions, test_size=2 * held_out, random_state=seed)
    val, test = train_test_split(rest, test_size=held_out, random_state=seed)
    return np.sort(train), np.sort(val), np.sort(test)


PART_UNUSED, PART_TRAIN, PART_VAL, PART_TEST = 0, 1, 2, 3


def exam_ids_sha256(exam_ids: np.ndarray) -> str:
    """Return the sha256 of the newline-joined exam IDs."""
    return hashlib.sha256("\n".join(map(str, exam_ids)).encode()).hexdigest()


@dataclass(frozen=True)
class SplitRecord:
    """The split of a run, as its checkpoints keep it.

    ``part`` is uint8 with one ``PART_*`` code per exam of the training HDF5, in
    exam ID order. ``sorted_exam_ids_sha256`` is the :func:`exam_ids_sha256` of
    the exam IDs of the training HDF5 in exam ID order.
    """

    name: SplitName
    sorted_exam_ids_sha256: str
    part: np.ndarray


def build_split_record(
    name: SplitName,
    meta: HDF5Meta,
    *,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_part_idx: np.ndarray,
) -> SplitRecord:
    """Return the record of a split given by file positions.

    Raises ``ValueError`` when the parts overlap.
    """
    part = np.full(meta.total_exams, PART_UNUSED, dtype=np.uint8)
    for code, idx in ((PART_TRAIN, train_idx), (PART_VAL, val_idx), (PART_TEST, test_part_idx)):
        if (part[idx] != PART_UNUSED).any():
            raise ValueError(f"the parts of {name} overlap")
        part[idx] = code
    order = exam_id_order(meta.exam_ids)
    return SplitRecord(
        name=name,
        sorted_exam_ids_sha256=exam_ids_sha256(meta.exam_ids[order]),
        part=part[order],
    )


@dataclass(frozen=True)
class ResolvedSplits:
    """Per-run split resolution result.

    ``train_idx``, ``val_idx`` and ``test_part_idx`` are positions in the training
    HDF5, in exam ID order. ``test_part_idx`` holds the exams that the split holds
    out. It is empty for a split file without ``test`` rows. ``test_idx`` spans
    the separate test HDF5 described by ``test_meta``. A preset without a test
    HDF5 has ``test_meta=None`` and an empty ``test_idx``. ``ids_absent`` counts,
    for each of ``train``, ``val`` and ``test``, the exams of the split file that
    the training HDF5 does not contain (exams that graph QC rejected). It is
    all zeros for ``split_normal``.
    """

    name: SplitName
    train_idx: np.ndarray
    val_idx: np.ndarray
    test_part_idx: np.ndarray
    test_idx: np.ndarray
    test_meta: HDF5Meta | None
    ids_absent: dict[str, int]
    record: SplitRecord


def resolve_splits(preset: TrainPreset, meta: HDF5Meta) -> ResolvedSplits:
    """Map the split that the preset selects onto the training HDF5.

    For a file split, exams that the HDF5 does not contain are skipped and
    counted for each part. A part of the file with no exam in the HDF5 raises
    ``ValueError``. A patient with exams in two parts is leakage and raises
    ``ValueError``. ``split_normal`` does not consider patients. For every split, a class with no validation positive has no
    F1-optimal threshold and raises ``ValueError``. A test HDF5 that is the
    training HDF5 raises ``ValueError``, because it holds train and val exams.
    """
    index = pd.Index(meta.exam_ids)
    if not index.is_unique:
        raise ValueError(f"{preset.dataset_path}: exam_id values are not unique")

    order = exam_id_order(meta.exam_ids)
    if preset.split == "split_normal":
        source = preset.split
        parts = {
            part: order[ranks]
            for part, ranks in zip(
                SPLIT_NAMES, draw_normal_split(meta.total_exams, preset.optim.seed), strict=True
            )
        }
        ids_absent = dict.fromkeys(SPLIT_NAMES, 0)
    else:
        source = preset.split_paths[preset.split]
        split = read_split_file(source)
        parts = {}
        ids_absent = {}
        for part, ids in zip(
            SPLIT_NAMES, (split.train_ids, split.val_ids, split.test_ids), strict=True
        ):
            positions = index.get_indexer(ids)
            parts[part] = positions[positions >= 0]
            ids_absent[part] = int((positions < 0).sum())
            if ids.size and parts[part].size == 0:
                raise ValueError(f"no {part} exam of {source} is in {preset.dataset_path}")

        if meta.patient_ids is not None:
            for first, second in (("train", "val"), ("train", "test"), ("val", "test")):
                small, large = sorted((parts[first], parts[second]), key=len)
                if not small.size:
                    continue
                if set(meta.patient_ids[small].flat).isdisjoint(meta.patient_ids[large].flat):
                    continue
                shared = np.intersect1d(
                    meta.patient_ids[parts[first]], meta.patient_ids[parts[second]]
                )
                if shared.size:
                    raise ValueError(
                        f"{shared.size} patients have exams in both {first} and {second} "
                        f"of {source}, e.g. {shared[:5].tolist()}"
                    )

    record = build_split_record(
        preset.split,
        meta,
        train_idx=parts["train"],
        val_idx=parts["val"],
        test_part_idx=parts["test"],
    )
    train_idx, val_idx, test_part_idx = (
        order[record.part == code].astype(np.int64) for code in (PART_TRAIN, PART_VAL, PART_TEST)
    )

    val_positives = meta.exam_labels[val_idx].sum(axis=0)
    empty = [
        name for name, count in zip(meta.class_names, val_positives, strict=True) if count == 0
    ]
    if empty:
        raise ValueError(
            f"val split of {source} has no positive exam for {empty}; "
            "per-class thresholds cannot be tuned"
        )

    if preset.test_dataset_path is None:
        test_meta = None
        test_idx = np.empty(0, dtype=np.int64)
    else:
        test_meta = read_hdf5_meta(Path(preset.test_dataset_path))
        assert_test_meta_compatible(meta, test_meta)
        test_idx = scorable_exams(
            record,
            test_meta,
            dataset_path=Path(preset.test_dataset_path),
            exam_ids=None,
            test_part=False,
        )
    return ResolvedSplits(
        name=preset.split,
        train_idx=train_idx,
        val_idx=val_idx,
        test_part_idx=test_part_idx,
        test_idx=test_idx,
        test_meta=test_meta,
        ids_absent=ids_absent,
        record=record,
    )


def scorable_exams(
    record: SplitRecord | None,
    meta: HDF5Meta,
    *,
    dataset_path: Path,
    exam_ids: Sequence[str] | None,
    test_part: bool,
) -> np.ndarray:
    """Return the sorted positions of the exams of ``meta`` that a checkpoint may score.

    ``record`` is the split record of the checkpoint. ``exam_ids`` selects
    listed exams, and ``test_part`` selects the test part of the split of the
    checkpoint. Without either, the selection is every exam of the file.

    On the training HDF5 of the checkpoint, a selection that holds a train or
    val exam of the split raises ``ValueError``. On another file, the selection
    is scored as it is.

    The guard identifies the training HDF5 by the sha256 of its exam IDs in exam
    ID order, so a copy with another row order is the training HDF5. It does not
    recognize a copy with a subset of the exams, and it scores such a file with
    no check.

    ``record`` is ``None`` for a checkpoint written before split records. Such
    a checkpoint scores every exam of any file with no check, its training
    HDF5 included. It refuses ``exam_ids`` and ``test_part``, because nothing
    can check that the selected exams are held out.
    """
    if exam_ids is not None and test_part:
        raise ValueError("select exams with an exam ID list or with the test part, not both")
    if record is None:
        if exam_ids is not None or test_part:
            raise ValueError(
                "the checkpoint has no split record, so the held-out status of the "
                f"selected exams of {dataset_path} cannot be checked; evaluate it with "
                "the commit that trained it"
            )
        return np.arange(meta.total_exams, dtype=np.int64)

    if exam_ids is None:
        selected = np.arange(meta.total_exams, dtype=np.int64)
    else:
        listed = np.asarray(exam_ids, dtype=str)
        positions = pd.Index(meta.exam_ids).get_indexer(listed)
        absent = listed[positions < 0]
        if absent.size:
            raise ValueError(
                f"{absent.size} listed exams are not in {dataset_path}, e.g. {absent[:5].tolist()}"
            )
        if np.unique(positions).size != positions.size:
            raise ValueError("the exam ID list repeats an exam")
        selected = np.sort(positions).astype(np.int64)

    order = exam_id_order(meta.exam_ids)
    if record.sorted_exam_ids_sha256 != exam_ids_sha256(meta.exam_ids[order]):
        if test_part:
            raise ValueError(
                f"{dataset_path} is not the training file of the checkpoint, so it has "
                f"no test part of {record.name}"
            )
        return selected
    part = np.empty_like(record.part)
    part[order] = record.part

    if test_part:
        test_positions = np.flatnonzero(part == PART_TEST).astype(np.int64)
        if test_positions.size == 0:
            raise ValueError(
                f"the split file of {record.name} has no test rows, so it has no test "
                f"part in {dataset_path}; its held-out exams come as an exam ID list"
            )
        return test_positions

    seen = selected[np.isin(part[selected], (PART_TRAIN, PART_VAL))]
    if seen.size:
        raise ValueError(
            f"{seen.size} selected exams of {dataset_path} are train or val exams of "
            f"{record.name}, e.g. {meta.exam_ids[seen[:5]].tolist()}; only held-out exams "
            "of the training file can be scored (evaluate --test-part, or an exam ID "
            "list of held-out exams)"
        )
    return selected
