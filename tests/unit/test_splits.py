"""Split-file contract, split resolution, and the exams a checkpoint may score.

The split file is shared by LYNX-ECG and the baselines, so these tests protect
the scientific invariants of a split: no exam in two parts, no patient in two
parts of a file split, every part of the file present in the training data, and
every class with at least one val positive for threshold tuning. The test rows
of a split file, the ``split_normal`` draw and :func:`scorable_exams` protect
the held-out exams: a checkpoint never scores an exam that its training saw.
"""

from __future__ import annotations

import gzip
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from write_patient_hash_split import patient_hash_val_mask

from config.train_models import TrainPreset
from tests.fixtures.synthetic_graph_hdf5 import write_current_hdf5
from training.hdf5_meta import HDF5Meta, read_hdf5_meta
from training.splits import (
    PART_TEST,
    PART_TRAIN,
    PART_VAL,
    build_split_record,
    draw_normal_split,
    read_split_file,
    resolve_splits,
    scorable_exams,
    write_split_file,
)

pytestmark = pytest.mark.unit

_CLASSES = ["ClassA", "ClassB"]


def _write_csv(path, text: str):
    path.write_text(text)
    return path


class TestReadSplitFile:
    def test_round_trip(self, tmp_path):
        path = tmp_path / "split.csv"
        write_split_file(path, train_ids=["3", "1"], val_ids=["2"])
        split = read_split_file(path)
        assert split.train_ids.tolist() == ["3", "1"]
        assert split.val_ids.tolist() == ["2"]
        assert split.test_ids.tolist() == []

    def test_reads_test_rows_and_ignores_other_columns_of_a_gzip_file(self, tmp_path):
        path = tmp_path / "splits.csv.gz"
        with gzip.open(path, "wt") as handle:
            handle.write("exam_id,split,in_code15\n1,train,False\n2,val,True\n3,test,False\n")
        split = read_split_file(path)
        assert split.train_ids.tolist() == ["1"]
        assert split.val_ids.tolist() == ["2"]
        assert split.test_ids.tolist() == ["3"]

    @pytest.mark.parametrize(
        ("text", "message"),
        [
            ("id,split\n1,train\n2,val\n", "header"),
            ("exam_id,split\n1,train\n1,val\n", "more than once"),
            ("exam_id,split\n1,train\n2,holdout\n", "split must be one of"),
            ("exam_id,split\n1,train\n2,test\n", "non-empty"),
            ("exam_id,split\n1,train\n2,train\n", "non-empty"),
            ("exam_id,split\n,train\n2,val\n", "must not be empty"),
        ],
    )
    def test_rejects_invalid_files(self, tmp_path, text, message):
        with pytest.raises(ValueError, match=message):
            read_split_file(_write_csv(tmp_path / "split.csv", text))

    def test_ids_stay_text(self, tmp_path):
        split = read_split_file(_write_csv(tmp_path / "s.csv", "exam_id,split\n007,train\n8,val\n"))
        assert split.train_ids.tolist() == ["007"]


def _meta(
    *, labels: np.ndarray, patient_ids: list[str] | None = None, first_id: int = 10
) -> HDF5Meta:
    n = labels.shape[0]
    return HDF5Meta(
        num_classes=len(_CLASSES),
        num_leads=2,
        class_names=list(_CLASSES),
        strat_fold=None,
        exam_labels=labels.astype(np.uint8),
        sampling_rate=500,
        total_exams=n,
        total_graphs=n,
        exam_ids=np.array([str(first_id + i) for i in range(n)]),
        patient_ids=None if patient_ids is None else np.array(patient_ids),
        node_feature_names=["amplitude", "t_norm_beat"],
        edge_attr_names=["delta_t", "delta_y"],
        graph_type="natural",
        graph_x_axis="index",
        node_reduction={
            "method": "pip_anchored",
            "target_nodes": 30,
            "normalize_distance_axes": True,
        },
    )


def _preset(tmp_path, train_ids, val_ids, *, test_ids=(), split_name="split_paper") -> TrainPreset:
    test_h5 = tmp_path / "test.h5"
    write_current_hdf5(test_h5, n_exams=4, label_names=tuple(_CLASSES), target_nodes=30)
    split = tmp_path / f"{split_name}.csv"
    write_split_file(split, train_ids=train_ids, val_ids=val_ids)
    with split.open("a") as handle:
        handle.writelines(f"{exam_id},test\n" for exam_id in test_ids)
    return TrainPreset.model_validate(
        {
            "run_name": "t",
            "dataset_path": "train.h5",
            "test_dataset_path": str(test_h5),
            "split": split_name,
            "split_paths": {split_name: str(split)},
        }
    )


def _normal_preset(seed: int) -> TrainPreset:
    return TrainPreset.model_validate(
        {
            "run_name": "t",
            "dataset_path": "train.h5",
            "test_dataset_path": None,
            "split": "split_normal",
            "optim": {"seed": seed},
        }
    )


_LABELS = np.array([[1, 0], [0, 1], [0, 0], [1, 1], [0, 0], [0, 1]])


class TestResolveSplits:
    def test_maps_exam_ids_to_sorted_positions(self, tmp_path):
        preset = _preset(tmp_path, train_ids=["15", "10", "11", "999"], val_ids=["13", "12"])
        splits = resolve_splits(preset, _meta(labels=_LABELS))
        assert splits.train_idx.tolist() == [0, 1, 5]
        assert splits.val_idx.tolist() == [2, 3]
        assert splits.ids_absent == {"train": 1, "val": 0, "test": 0}
        assert splits.test_part_idx.size == 0
        assert splits.test_idx.tolist() == [0, 1, 2, 3]
        assert set(splits.train_idx).isdisjoint(splits.val_idx)

    def test_test_rows_are_the_test_part_and_absent_exams_are_counted(self, tmp_path):
        preset = _preset(
            tmp_path,
            train_ids=["10", "11", "998"],
            val_ids=["13", "12", "999"],
            test_ids=["15", "14", "997", "996"],
        )
        meta = _meta(labels=_LABELS)
        splits = resolve_splits(preset, meta)
        assert splits.train_idx.tolist() == [0, 1]
        assert splits.val_idx.tolist() == [2, 3]
        assert splits.test_part_idx.tolist() == [4, 5]
        assert splits.ids_absent == {"train": 1, "val": 1, "test": 2}
        assert _score(splits.record, meta, test_part=True) == [4, 5]
        assert _score(splits.record, meta, exam_ids=["15"]) == [5]
        with pytest.raises(ValueError, match=r"1 selected exams .* split_paper"):
            _score(splits.record, meta, exam_ids=["15", "13"])

    def test_part_with_no_exam_in_the_dataset_is_rejected(self, tmp_path):
        preset = _preset(tmp_path, train_ids=["10", "11"], val_ids=["13"], test_ids=["999"])
        with pytest.raises(ValueError, match="no test exam"):
            resolve_splits(preset, _meta(labels=_LABELS))

    @pytest.mark.parametrize("split_name", ["split_paper", "split_patient_free"])
    def test_patient_in_both_splits_is_rejected(self, tmp_path, split_name):
        preset = _preset(tmp_path, train_ids=["10", "11"], val_ids=["13"], split_name=split_name)
        patients = ["p0", "p1", "p2", "p1", "p4", "p5"]
        with pytest.raises(ValueError, match="1 patients"):
            resolve_splits(preset, _meta(labels=_LABELS, patient_ids=patients))

    @pytest.mark.parametrize("seen_part", ["train", "val"])
    def test_patient_of_the_test_part_in_train_or_val_is_rejected(self, tmp_path, seen_part):
        preset = _preset(tmp_path, train_ids=["10", "11"], val_ids=["13"], test_ids=["15"])
        patients = ["p0", "p1", "p2", "p3", "p4", "p0" if seen_part == "train" else "p3"]
        with pytest.raises(ValueError, match=f"1 patients have exams in both {seen_part} and test"):
            resolve_splits(preset, _meta(labels=_LABELS, patient_ids=patients))

    def test_class_without_val_positive_is_rejected(self, tmp_path):
        preset = _preset(tmp_path, train_ids=["10", "13"], val_ids=["11", "12"])
        with pytest.raises(ValueError, match="ClassA"):
            resolve_splits(preset, _meta(labels=_LABELS))

    def test_split_normal_ignores_patients_and_records_its_parts(self):
        labels = np.tile([[1, 0], [0, 1]], (10, 1))
        splits = resolve_splits(_normal_preset(0), _meta(labels=labels, patient_ids=["p"] * 20))
        train, val, test = draw_normal_split(20, 0)
        assert splits.train_idx.tolist() == train.tolist()
        assert splits.val_idx.tolist() == val.tolist()
        assert splits.test_part_idx.tolist() == test.tolist()
        assert splits.ids_absent == {"train": 0, "val": 0, "test": 0}
        expected = np.zeros(20, dtype=np.uint8)
        expected[train], expected[val], expected[test] = PART_TRAIN, PART_VAL, PART_TEST
        assert splits.record.name == "split_normal"
        assert splits.record.part.tolist() == expected.tolist()

    def test_test_set_that_is_the_training_file_is_rejected(self, tmp_path):
        h5 = write_current_hdf5(
            tmp_path / "train.h5", n_exams=20, label_names=tuple(_CLASSES), target_nodes=30
        )
        meta = replace(read_hdf5_meta(h5), exam_labels=np.ones((20, 2), dtype=np.uint8))
        preset = _normal_preset(0).model_copy(
            update={"dataset_path": str(h5), "test_dataset_path": str(h5)}
        )
        with pytest.raises(ValueError, match=r"18 selected exams .* train or val exams"):
            resolve_splits(preset, meta)

    def test_split_normal_class_without_val_positive_is_rejected(self):
        train, _, _ = draw_normal_split(20, 0)
        labels = np.zeros((20, 2), dtype=np.uint8)
        labels[:, 0] = 1
        labels[train, 1] = 1
        with pytest.raises(ValueError, match="ClassB"):
            resolve_splits(_normal_preset(0), _meta(labels=labels))


class TestDrawNormalSplit:
    @pytest.mark.parametrize("n", [10, 19, 101, 2317])
    def test_parts_hold_every_exam_once_with_a_tenth_each_for_val_and_test(self, n):
        train, val, test = draw_normal_split(n, 7)
        assert np.sort(np.concatenate([train, val, test])).tolist() == list(range(n))
        assert val.size == test.size == n // 10
        assert train.size == n - 2 * (n // 10)
        for part in (train, val, test):
            assert part.dtype == np.int64
            assert np.all(np.diff(part) > 0)

    def test_seed_fixes_the_draw(self):
        first, second = draw_normal_split(500, 3), draw_normal_split(500, 3)
        assert all(np.array_equal(a, b) for a, b in zip(first, second, strict=True))
        other = draw_normal_split(500, 4)
        assert not np.array_equal(first[2], other[2])

    def test_known_draw(self):
        train, val, test = draw_normal_split(20, 0)
        assert val.tolist() == [1, 18]
        assert test.tolist() == [8, 19]
        assert train.tolist() == [0, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15, 16, 17]


_N_EXAMS = 20
_LABELS_20 = np.tile([[1, 0], [0, 1]], (_N_EXAMS // 2, 1))


def _normal_record():
    meta = _meta(labels=_LABELS_20)
    train, val, test = draw_normal_split(_N_EXAMS, 0)
    record = build_split_record(
        "split_normal", meta, train_idx=train, val_idx=val, test_part_idx=test
    )
    return meta, record, (train, val, test)


def _score(record, meta, *, exam_ids=None, test_part=False):
    return scorable_exams(
        record, meta, dataset_path=Path("train.h5"), exam_ids=exam_ids, test_part=test_part
    ).tolist()


class TestScorableExams:
    def test_test_part_is_exactly_the_held_out_exams(self):
        meta, record, (_, _, test) = _normal_record()
        assert _score(record, meta, test_part=True) == test.tolist()

    @pytest.mark.parametrize("part", [0, 1])
    def test_listed_train_or_val_exam_is_rejected(self, part):
        meta, record, parts = _normal_record()
        seen = meta.exam_ids[parts[part][0]]
        held_out = meta.exam_ids[parts[2]].tolist()
        assert _score(record, meta, exam_ids=held_out) == parts[2].tolist()
        with pytest.raises(
            ValueError, match=r"1 selected exams .* train or val exams of split_normal"
        ):
            _score(record, meta, exam_ids=[*held_out, seen])

    def test_whole_training_file_is_rejected(self):
        meta, record, (train, val, _) = _normal_record()
        with pytest.raises(ValueError, match=f"{train.size + val.size} selected exams"):
            _score(record, meta)

    def test_held_out_list_of_another_split_that_overlaps_train_is_rejected(self, tmp_path):
        labels = np.tile([[1, 0], [0, 1], [1, 1]], (4, 1))
        meta = _meta(labels=labels)
        paper = resolve_splits(
            _preset(tmp_path, train_ids=[str(i) for i in range(10, 18)], val_ids=["18", "19"]),
            meta,
        ).record
        patient_free_held_out = ["16", "17", "20", "21"]
        with pytest.raises(ValueError, match=r"2 selected exams .* split_paper"):
            _score(paper, meta, exam_ids=patient_free_held_out)
        assert _score(paper, meta, exam_ids=["20", "21"]) == [10, 11]

    def test_file_split_has_no_test_part(self):
        meta, _, _ = _normal_record()
        paper = build_split_record(
            "split_paper",
            meta,
            train_idx=np.arange(0, 16),
            val_idx=np.arange(16, 18),
            test_part_idx=np.empty(0, dtype=np.int64),
        )
        with pytest.raises(ValueError, match="split_paper has no test rows"):
            _score(paper, meta, test_part=True)

    def test_another_file_is_scored_whole(self):
        _, record, _ = _normal_record()
        other = _meta(labels=_LABELS_20, first_id=1000)
        assert _score(record, other) == list(range(_N_EXAMS))
        assert _score(record, other, exam_ids=["1003", "1001"]) == [1, 3]
        with pytest.raises(ValueError, match="not the training file"):
            _score(record, other, test_part=True)

    def test_checkpoint_without_record_scores_only_a_whole_file(self):
        meta, _, _ = _normal_record()
        assert _score(None, meta) == list(range(_N_EXAMS))
        for selection in ({"exam_ids": ["10"]}, {"test_part": True}):
            with pytest.raises(ValueError, match="no split record"):
                _score(None, meta, **selection)

    def test_record_rejects_overlapping_parts(self):
        meta, _, (train, val, test) = _normal_record()
        with pytest.raises(ValueError, match="overlap"):
            build_split_record(
                "split_normal",
                meta,
                train_idx=train,
                val_idx=np.append(val, train[0]),
                test_part_idx=test,
            )


class TestPatientHashSplit:
    def test_matches_the_split_the_paper_computed_at_load_time(self):
        # Values from sha256(f"{patient_id}:{seed}") % 10000 < val_fraction * 10000.
        patients = np.array([str(i) for i in range(40)])
        mask = patient_hash_val_mask(patients, val_fraction=0.2, seed=42)
        assert np.flatnonzero(mask).tolist() == [2, 11, 17, 25, 26, 27, 32, 36]

    def test_keeps_each_patient_in_one_split(self):
        patients = np.repeat(np.array([str(i) for i in range(50)]), 3)
        mask = patient_hash_val_mask(patients, val_fraction=0.3, seed=1)
        assert mask.reshape(50, 3).all(axis=1).sum() == mask.reshape(50, 3).any(axis=1).sum()
