from __future__ import annotations

import gzip
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pytest
from write_patient_hash_split import patient_hash_val_mask

from lynx_ecg.config.training import TrainPreset
from lynx_ecg.training.graph_file import GraphFile
from lynx_ecg.training.splits import (
    canonical_patient_ids,
    held_out_exams,
    read_split_file,
    resolve_split,
    write_split_file,
)
from tests.fixtures.training import split_of, write_graph_file

pytestmark = pytest.mark.unit


@pytest.fixture(scope="module")
def file(tmp_path_factory) -> GraphFile:
    """Exams T0 to T19, where the even ones are positive for A and the odd ones for B."""
    path = tmp_path_factory.mktemp("splits") / "train.h5"
    return write_graph_file(path, n_exams=20, label_names=("A", "B"))


def _preset(split: str = "split_normal", path: Path | None = None, seed: int = 0) -> TrainPreset:
    values: dict[str, Any] = {
        "run_name": "t",
        "dataset_path": "train.h5",
        "test_dataset_path": None,
        "split": split,
        "split_paths": {} if path is None else {split: str(path)},
        "optim": {"seed": seed},
    }
    return TrainPreset.model_validate(values)


def _ids(file: GraphFile, exams: np.ndarray) -> list[str]:
    return file.exam_ids[exams].tolist()


def _write(path: Path, **parts: list[str]) -> TrainPreset:
    rows = [f"{exam_id},{part}" for part, ids in parts.items() for exam_id in ids]
    path.write_text("\n".join(["exam_id,split", *rows]) + "\n")
    return _preset("split_paper", path)


def test_split_files_keep_ids_as_text(tmp_path: Path) -> None:
    path = tmp_path / "split.csv"
    write_split_file(path, train_ids=["007", "1"], val_ids=["2"])
    parts = read_split_file(path)
    assert {part: ids.tolist() for part, ids in parts.items()} == {
        "train": ["007", "1"],
        "val": ["2"],
        "test": [],
    }
    with gzip.open(tmp_path / "split.csv.gz", "wt") as stream:
        stream.write("exam_id,split,in_code15\n1,train,False\n2,val,True\n3,test,False\n")
    assert read_split_file(tmp_path / "split.csv.gz")["test"].tolist() == ["3"]


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("id,split\n1,train\n2,val\n", "needs the columns"),
        ("exam_id,split\n1,train\n1,val\n", "empty or repeated"),
        ("exam_id,split\n,train\n2,val\n", "empty or repeated"),
        ("exam_id,split\n1,train\n2,holdout\n", "split must be one of"),
        ("exam_id,split\n1,train\n2,test\n", "train and val must both have exams"),
    ],
)
def test_malformed_split_files_are_refused(tmp_path: Path, text: str, message: str) -> None:
    (tmp_path / "split.csv").write_text(text)
    with pytest.raises(ValueError, match=message):
        read_split_file(tmp_path / "split.csv")


def test_a_split_file_selects_exams_by_id(tmp_path: Path, file: GraphFile) -> None:
    preset = _write(tmp_path / "s.csv", train=["T10", "T2", "X"], val=["T1", "T4"], test=["T7"])
    split, absent = resolve_split(preset, file)
    parts = {part: _ids(file, split.part(part, file)) for part in ("train", "val", "test")}
    assert parts == {"train": ["T2", "T10"], "val": ["T1", "T4"], "test": ["T7"]}
    assert absent == {"train": 1, "val": 0, "test": 0} and split.is_of(file)

    for parts, message in (
        ({"train": ["T0"], "val": ["T1", "T2"], "test": ["X"]}, "no test exam"),
        ({"train": ["T0"], "val": ["T1", "T3"]}, r"no positive exam of \['A'\]"),
    ):
        with pytest.raises(ValueError, match=message):
            resolve_split(_write(tmp_path / "bad.csv", **parts), file)


@pytest.mark.parametrize("second_part", ["val", "test"])
def test_a_patient_in_two_parts_is_refused(tmp_path: Path, second_part: str) -> None:
    file = write_graph_file(tmp_path / "train.h5", n_exams=8, label_names=("A", "B"))
    with h5py.File(file.path, "r+") as h5:
        patients = h5["exam_patient_id"][:]
        h5["exam_patient_id"][:] = [b"12", *patients[1:7], b"12.0"]
    parts = {"train": ["T0", "T1"], "val": ["T2", "T3"], "test": ["T4"]}
    preset = _write(tmp_path / "s.csv", **parts)
    resolve_split(preset, GraphFile.read(file.path))
    parts[second_part].append("T7")
    with pytest.raises(ValueError, match=rf"1 patients .* train and {second_part} .*\['12'\]"):
        resolve_split(_write(tmp_path / "s.csv", **parts), GraphFile.read(file.path))


def test_patient_ids_have_one_form() -> None:
    ids = np.array([b"7", "7.0", "+7", 7, 7.0, " 7 ", "70", "-0.0", "A.0", "+A"], dtype=object)
    assert canonical_patient_ids(ids).tolist() == ["7"] * 6 + ["70", "0", "A.0", "+A"]
    with pytest.raises(ValueError, match="3 exams have no patient ID"):
        canonical_patient_ids(np.array(["1", "nan", "", "-Infinity"]))


def test_split_normal_draws_the_same_parts_for_a_seed(file: GraphFile) -> None:
    split, _ = resolve_split(_preset(), file)
    # Runs that are already trained need this exact draw.
    assert np.flatnonzero(split.codes == 2).tolist() == [1, 18]
    assert np.flatnonzero(split.codes == 3).tolist() == [8, 19]
    assert np.count_nonzero(split.codes == 1) == 16
    assert resolve_split(_preset(), file)[0] == split
    assert resolve_split(_preset(seed=1), file)[0] != split


def test_only_held_out_exams_can_be_scored(tmp_path: Path, file: GraphFile) -> None:
    split = split_of(file, [1] * 14 + [2] * 3 + [3] * 2 + [0])
    everything = list(range(20))
    assert _ids(file, held_out_exams(split, file, test_part=True)) == ["T17", "T18"]
    assert _ids(file, held_out_exams(split, file, exam_ids=["T19", "T17"])) == ["T17", "T19"]
    for exam_ids in (None, ["T18", "T0"], ["T14"]):
        with pytest.raises(ValueError, match="are train or val exams"):
            held_out_exams(split, file, exam_ids=exam_ids)
    for exam_ids, message in ((["T1", "Y"], "1 listed exams"), (["T18", "T18"], "repeats")):
        with pytest.raises(ValueError, match=message):
            held_out_exams(split, file, exam_ids=exam_ids)

    other = write_graph_file(tmp_path / "other.h5", n_exams=19, label_names=("A", "B"))
    assert held_out_exams(split, other).tolist() == everything[:19]
    assert held_out_exams(None, file).tolist() == everything
    for options in ({"exam_ids": ["T0"]}, {"test_part": True}):
        with pytest.raises(ValueError, match="no split record"):
            held_out_exams(None, file, **options)
    with pytest.raises(ValueError, match="not both"):
        held_out_exams(split, file, exam_ids=["T0"], test_part=True)
    with pytest.raises(ValueError, match="not the training file"):
        held_out_exams(split, other, test_part=True)
    with pytest.raises(ValueError, match="has no test part"):
        held_out_exams(split_of(file, [1] * 18 + [2] * 2), file, test_part=True)


def test_patient_hash_split_keeps_patients_together() -> None:
    patients = np.array([str(i) for i in range(40)])
    chosen = np.flatnonzero(patient_hash_val_mask(patients, val_fraction=0.2, seed=42))
    # The published split needs this exact draw.
    assert chosen.tolist() == [2, 11, 17, 25, 26, 27, 32, 36]
    repeated = patient_hash_val_mask(np.repeat(patients, 3), val_fraction=0.2, seed=42)
    assert np.flatnonzero(repeated.reshape(40, 3).all(axis=1)).tolist() == chosen.tolist()
    assert repeated.sum() == 3 * chosen.size
