"""Named splits of the training HDF5 and the exams a checkpoint may score."""

from __future__ import annotations

import hashlib
import math
import re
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
    """Exam IDs of the train, validation and test rows, as text."""

    train_ids: np.ndarray
    val_ids: np.ndarray
    test_ids: np.ndarray


_MISSING_PATIENT_SENTINELS = frozenset(
    {
        "",
        "nan",
        "none",
        "null",
        "na",
        "n/a",
        "inf",
        "-inf",
        "+inf",
        "infinity",
        "-infinity",
        "+infinity",
    }
)
_INT_DECIMAL_RE = re.compile(r"^([+-]?\d+)\.0+$")
_ZERO_DIGITS_RE = re.compile(r"^[+-]?0+$")


def _normalize_patient_text(text: str) -> str:
    s = text.strip()
    if s.lower() in _MISSING_PATIENT_SENTINELS:
        raise ValueError(f"patient_ids contains missing or non-finite value {text!r}")
    if "." in s:
        match = _INT_DECIMAL_RE.match(s)
        if match is not None:
            s = match.group(1)
    if s.startswith("+") and len(s) > 1 and s[1:].isdigit():
        s = s[1:]
    if s.startswith("-") and _ZERO_DIGITS_RE.match(s) is not None:
        s = s[1:]
    return s


def canonical_patient_ids(raw: np.ndarray) -> np.ndarray:
    """Validate and canonicalize patient IDs so missing/NaN or '123' vs '123.0' cannot hide leaks."""
    kind = raw.dtype.kind
    if kind == "f":
        if not np.all(np.isfinite(raw)):
            raise ValueError("patient_ids contains non-finite values")
        return raw
    if kind in ("i", "u", "b"):
        return raw
    flat = raw.ravel().tolist() if kind != "O" else raw.ravel()
    out: list[str] = []
    cache: dict[object, str] = {}
    for value in flat:
        if isinstance(value, (bytes, str)):
            cached = cache.get(value)
            if cached is None:
                text = value.decode("utf-8") if isinstance(value, bytes) else value
                cached = _normalize_patient_text(text)
                cache[value] = cached
            out.append(cached)
            continue
        if isinstance(value, bytearray):
            out.append(_normalize_patient_text(bytes(value).decode("utf-8")))
            continue
        if value is None:
            raise ValueError("patient_ids contains missing/NaN values")
        if isinstance(value, (float, np.floating)):
            fval = float(value)
            if not math.isfinite(fval):
                raise ValueError("patient_ids contains non-finite values")
            out.append(_normalize_patient_text(str(fval)))
            continue
        try:
            is_na = bool(pd.isna(value))
        except (TypeError, ValueError):
            is_na = False
        if is_na:
            raise ValueError("patient_ids contains missing/NaN values")
        key = (type(value), value)
        cached = cache.get(key)
        if cached is None:
            cached = _normalize_patient_text(str(value))
            cache[key] = cached
        out.append(cached)
    result = np.empty(len(out), dtype=object)
    result[:] = out
    return result.reshape(raw.shape)


def read_split_file(path: Path | str) -> SplitFile:
    """Read and validate a split CSV. A ``.gz`` file is read as gzip."""
    path = Path(path)
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    if not set(SPLIT_COLUMNS) <= set(frame.columns):
        raise ValueError(
            f"{path}: header must hold the columns {','.join(SPLIT_COLUMNS)}, "
            f"got {','.join(map(str, frame.columns))}"
        )
    ids = frame["exam_id"].str.strip()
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
    """Return the positions of ``exam_ids`` in exam ID order."""
    ids = np.asarray(exam_ids, dtype=str)
    return np.lexsort((ids, np.char.str_len(ids)))


def draw_normal_split(total_exams: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Draw the train, val and test parts of ``split_normal`` by exam."""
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
    """The split of a run, as its checkpoints keep it."""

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
    """Return the record of a split given by file positions."""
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
    """Per-run split resolution result."""

    name: SplitName
    train_idx: np.ndarray
    val_idx: np.ndarray
    test_part_idx: np.ndarray
    test_idx: np.ndarray
    test_meta: HDF5Meta | None
    ids_absent: dict[str, int]
    record: SplitRecord


def resolve_splits(preset: TrainPreset, meta: HDF5Meta) -> ResolvedSplits:
    """Map the split that the preset selects onto the training HDF5."""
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
            pids = canonical_patient_ids(meta.patient_ids)
            for first, second in (("train", "val"), ("train", "test"), ("val", "test")):
                small, large = sorted((parts[first], parts[second]), key=len)
                if not small.size:
                    continue
                if set(pids[small].flat).isdisjoint(pids[large].flat):
                    continue
                shared = np.intersect1d(pids[parts[first]], pids[parts[second]])
                if shared.size:
                    sample_ids = shared[:5].tolist()
                    if meta.patient_ids.dtype.kind == "S" or (
                        meta.patient_ids.dtype.kind == "O"
                        and meta.patient_ids.size
                        and all(isinstance(v, (bytes, bytearray)) for v in meta.patient_ids.flat)
                    ):
                        sample_ids = [
                            v.encode("utf-8") if isinstance(v, str) else v for v in sample_ids
                        ]
                    raise ValueError(
                        f"{shared.size} patients have exams in both {first} and {second} "
                        f"of {source}, e.g. {sample_ids}"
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
    """Return sorted exam positions of ``meta`` that a checkpoint may score.

    Matches the training HDF5 by the SHA-256 of its sorted exam IDs (row-order
    invariant); a subset copy of the training HDF5 has a different digest and is
    treated as external without checking overlap.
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
