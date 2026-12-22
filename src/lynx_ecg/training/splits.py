"""Which exams of the training file are for training, validation and test."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split

from lynx_ecg.config.training import SplitName, TrainPreset
from lynx_ecg.training.graph_file import GraphFile

PARTS = ("train", "val", "test")
_CODES = {part: code for code, part in enumerate(PARTS, start=1)}


def canonical_patient_ids(patient_ids: np.ndarray) -> np.ndarray:
    """Patient IDs as text, with one form per patient, so that '123.0' cannot hide a '123'."""
    ids = pd.Series(patient_ids).map(lambda v: v.decode() if isinstance(v, bytes) else str(v))
    ids = ids.str.strip().str.replace(r"^\+?(-?\d+)(\.0+)?$", r"\1", regex=True)
    ids = ids.replace("-0", "0")
    unsigned = ids.str.lower().str.lstrip("+-")
    missing = unsigned.isin(["", "nan", "none", "null", "na", "n/a", "inf", "infinity"])
    if missing.any():
        raise ValueError(f"{int(missing.sum())} exams have no patient ID")
    return ids.to_numpy(dtype=str)


def read_split_file(path: Path | str) -> dict[str, np.ndarray]:
    """Read the exam IDs of each part from a CSV with the columns ``exam_id`` and ``split``."""
    table = pd.read_csv(path, dtype=str, keep_default_na=False)
    if not {"exam_id", "split"} <= set(table.columns):
        raise ValueError(f"{path}: needs the columns exam_id and split, got {list(table.columns)}")
    ids = table["exam_id"].str.strip()
    if (ids == "").any() or ids.duplicated().any():
        raise ValueError(f"{path}: an exam_id is empty or repeated")
    if unknown := set(table["split"]) - set(PARTS):
        raise ValueError(f"{path}: split must be one of {PARTS}, got {sorted(unknown)}")
    parts = {part: ids[table["split"] == part].to_numpy(dtype=str) for part in PARTS}
    if not parts["train"].size or not parts["val"].size:
        raise ValueError(f"{path}: train and val must both have exams")
    return parts


def write_split_file(path: Path | str, *, train_ids: Sequence[str], val_ids: Sequence[str]) -> None:
    parts = ["train"] * len(train_ids) + ["val"] * len(val_ids)
    pd.DataFrame({"exam_id": [*train_ids, *val_ids], "split": parts}).to_csv(path, index=False)
    read_split_file(path)


@dataclass(frozen=True)
class Split:
    """The part of every exam of the training file, in exam ID order: 0 unused, 1 to 3 a part."""

    name: SplitName
    exam_ids_sha256: str
    codes: np.ndarray

    @classmethod
    def from_checkpoint(cls, state: dict[str, Any]) -> Split:
        saved = state["split"]
        return cls(saved["name"], saved["sorted_exam_ids_sha256"], saved["part"].numpy())

    def to_checkpoint(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "sorted_exam_ids_sha256": self.exam_ids_sha256,
            "part": torch.from_numpy(self.codes),
        }

    def part(self, part: str, file: GraphFile) -> np.ndarray:
        """File positions of a part, in exam ID order."""
        return file.by_id[self.codes == _CODES[part]]

    def is_of(self, file: GraphFile) -> bool:
        """Whether ``file`` holds exactly the exams of the split, in any order."""
        return self.exam_ids_sha256 == file.exam_ids_sha256

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, Split)
            and (self.name, self.exam_ids_sha256) == (other.name, other.exam_ids_sha256)
            and np.array_equal(self.codes, other.codes)
        )


def _draw_by_exam(num_exams: int, seed: int) -> dict[str, np.ndarray]:
    """Draw 80% train, 10% val and 10% test exams, without looking at patients."""
    held_out = num_exams // 10
    if held_out == 0:
        raise ValueError(f"split_normal needs at least 10 exams, got {num_exams}")
    train, rest = train_test_split(np.arange(num_exams), test_size=2 * held_out, random_state=seed)
    val, test = train_test_split(rest, test_size=held_out, random_state=seed)
    return {"train": train, "val": val, "test": test}


def _require_disjoint_patients(ranks: dict[str, np.ndarray], file: GraphFile, source: str) -> None:
    if file.patient_ids is None:
        return
    patients = canonical_patient_ids(file.patient_ids)[file.by_id]
    for first, second in combinations(PARTS, 2):
        shared = np.intersect1d(patients[ranks[first]], patients[ranks[second]])
        if shared.size:
            raise ValueError(
                f"{shared.size} patients have exams in both {first} and {second} of {source}, "
                f"e.g. {shared[:5].tolist()}"
            )


def resolve_split(preset: TrainPreset, file: GraphFile) -> tuple[Split, dict[str, int]]:
    """Return the split of the preset, and how many of its exams are not in the file."""
    index = pd.Index(file.exam_ids[file.by_id])
    if not index.is_unique:
        raise ValueError(f"{file.path}: an exam_id is repeated")
    absent = dict.fromkeys(PARTS, 0)
    if preset.split == "split_normal":
        ranks = _draw_by_exam(file.num_exams, preset.optim.seed)
    else:
        source = preset.split_paths[preset.split]
        ranks = {}
        for part, ids in read_split_file(source).items():
            found = index.get_indexer(ids)
            ranks[part], absent[part] = found[found >= 0], int((found < 0).sum())
            if ids.size and not ranks[part].size:
                raise ValueError(f"no {part} exam of {source} is in {file.path}")
        _require_disjoint_patients(ranks, file, source)
    codes = np.zeros(file.num_exams, dtype=np.uint8)
    for part in PARTS:
        codes[ranks[part]] = _CODES[part]
    split = Split(preset.split, file.exam_ids_sha256, codes)
    positives = file.labels[split.part("val", file)].sum(axis=0)
    if not positives.all():
        empty = [name for name, count in zip(file.class_names, positives, strict=True) if not count]
        raise ValueError(f"val has no positive exam of {empty}, so it cannot tune thresholds")
    return split, absent


def held_out_exams(
    split: Split | None,
    file: GraphFile,
    *,
    exam_ids: Sequence[str] | None = None,
    test_part: bool = False,
) -> np.ndarray:
    """File positions to score: the listed exams, the test part, or all. Never train or val exams.

    A copy of a part of the training file counts as another file, so its exams are not checked.
    """
    if exam_ids is not None and test_part:
        raise ValueError("choose a list of exams or the test part, not both")
    if split is None and (exam_ids is not None or test_part):
        raise ValueError(
            "the checkpoint has no split record, so its train and val exams are unknown"
        )
    selected = np.arange(file.num_exams)
    if exam_ids is not None:
        found = pd.Index(file.exam_ids).get_indexer(np.asarray(exam_ids, dtype=str))
        if (found < 0).any():
            absent = [name for name, at in zip(exam_ids, found, strict=True) if at < 0]
            raise ValueError(f"{len(absent)} listed exams are not in {file.path}: {absent[:5]}")
        selected = np.unique(found)
        if selected.size != found.size:
            raise ValueError("the exam ID list repeats an exam")
    if split is None or not split.is_of(file):
        if test_part:
            raise ValueError(f"{file.path} is not the training file, so it has no test part")
        return selected
    if test_part:
        selected = np.sort(split.part("test", file))
        if not selected.size:
            raise ValueError(f"{split.name} has no test part; score another dataset instead")
        return selected
    seen = np.intersect1d(selected, np.r_[split.part("train", file), split.part("val", file)])
    if seen.size:
        raise ValueError(
            f"{seen.size} selected exams are train or val exams of {split.name}, "
            f"e.g. {file.exam_ids[seen[:5]].tolist()}; score another dataset, "
            "the test part of the split (--test-part) or held-out exams (--exam-ids)"
        )
    return selected
