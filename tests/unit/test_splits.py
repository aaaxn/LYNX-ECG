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
_LABELS = np.array([[1, 0], [0, 1], [0, 0], [1, 1], [0, 0], [0, 1]])
_LABELS_20 = np.tile([[1, 0], [0, 1]], (10, 1))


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
        graph_x_axis="time_int",
        amplitude_normalization=None,
        node_reduction={
            "method": "vw_pip",
            "target_nodes": 30,
            "pip_steps": 3,
            "metric": "l2",
            "protect_p_t": True,
            "max_gap_ms": None,
        },
        compact_v2_spec={
            "storage_format": "compact_nodes_v2",
            "amplitude_quant_scale": 256,
            "rpeak_detection_method": "global_vcg",
            "post_r_fraction": 0.5,
            "graph_leads": [0, 1],
        },
    )


def _preset(
    tmp_path: Path, train_ids, val_ids, *, test_ids=(), split_name="split_paper"
) -> TrainPreset:
    test_h5 = tmp_path / "test.h5"
    write_current_hdf5(test_h5, n_exams=4, label_names=tuple(_CLASSES), target_nodes=30)
    split = tmp_path / f"{split_name}.csv"
    write_split_file(split, train_ids=train_ids, val_ids=val_ids)
    with split.open("a") as f:
        f.writelines(f"{eid},test\n" for eid in test_ids)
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


def _score(record, meta, *, exam_ids=None, test_part=False):
    return scorable_exams(
        record, meta, dataset_path=Path("train.h5"), exam_ids=exam_ids, test_part=test_part
    ).tolist()


def test_read_split_file_round_trip_gzip_text_ids_and_rejections(tmp_path: Path) -> None:
    p = tmp_path / "split.csv"
    write_split_file(p, train_ids=["007", "1"], val_ids=["2"])
    s = read_split_file(p)
    assert (
        s.train_ids.tolist() == ["007", "1"]
        and s.val_ids.tolist() == ["2"]
        and s.test_ids.tolist() == []
    )

    gz = tmp_path / "splits.csv.gz"
    with gzip.open(gz, "wt") as h:
        h.write("exam_id,split,in_code15\n1,train,False\n2,val,True\n3,test,False\n")
    gs = read_split_file(gz)
    assert (gs.train_ids.tolist(), gs.val_ids.tolist(), gs.test_ids.tolist()) == (
        ["1"],
        ["2"],
        ["3"],
    )

    for text, msg in (
        ("id,split\n1,train\n2,val\n", "header"),
        ("exam_id,split\n1,train\n1,val\n", "more than once"),
        ("exam_id,split\n1,train\n2,holdout\n", "split must be one of"),
        ("exam_id,split\n1,train\n2,test\n", "non-empty"),
        ("exam_id,split\n,train\n2,val\n", "must not be empty"),
    ):
        bad = tmp_path / "bad.csv"
        bad.write_text(text)
        with pytest.raises(ValueError, match=msg):
            read_split_file(bad)


def test_resolve_splits_file_parts_patient_overlap_and_val_positives(tmp_path: Path) -> None:
    p1 = _preset(tmp_path, train_ids=["15", "10", "11", "999"], val_ids=["13", "12"])
    s1 = resolve_splits(p1, _meta(labels=_LABELS))
    assert (s1.train_idx.tolist(), s1.val_idx.tolist(), s1.test_idx.tolist()) == (
        [0, 1, 5],
        [2, 3],
        [0, 1, 2, 3],
    )
    assert s1.ids_absent == {"train": 1, "val": 0, "test": 0}

    p2 = _preset(
        tmp_path,
        train_ids=["10", "11", "998"],
        val_ids=["13", "12", "999"],
        test_ids=["15", "14", "997"],
    )
    m2 = _meta(labels=_LABELS)
    s2 = resolve_splits(p2, m2)
    assert (s2.train_idx.tolist(), s2.val_idx.tolist(), s2.test_part_idx.tolist()) == (
        [0, 1],
        [2, 3],
        [4, 5],
    )
    assert _score(s2.record, m2, test_part=True) == [4, 5] and _score(
        s2.record, m2, exam_ids=["15"]
    ) == [5]
    with pytest.raises(ValueError, match=r"1 selected exams .* split_paper"):
        _score(s2.record, m2, exam_ids=["15", "13"])

    with pytest.raises(ValueError, match="no test exam"):
        resolve_splits(
            _preset(tmp_path, train_ids=["10", "11"], val_ids=["13"], test_ids=["999"]), m2
        )
    with pytest.raises(ValueError, match="ClassA"):
        resolve_splits(_preset(tmp_path, train_ids=["10", "13"], val_ids=["11", "12"]), m2)

    p_pf = _preset(
        tmp_path, train_ids=["10", "11"], val_ids=["13"], split_name="split_patient_free"
    )
    with pytest.raises(ValueError, match="1 patients"):
        resolve_splits(
            p_pf, _meta(labels=_LABELS, patient_ids=["p0", "p1", "p2", "p1", "p4", "p5"])
        )
    for seen_part, bad_p in (("train", "p0"), ("val", "p3")):
        p_t = _preset(tmp_path, train_ids=["10", "11"], val_ids=["13"], test_ids=["15"])
        with pytest.raises(ValueError, match=f"1 patients have exams in both {seen_part} and test"):
            resolve_splits(
                p_t, _meta(labels=_LABELS, patient_ids=["p0", "p1", "p2", "p3", "p4", bad_p])
            )

    s_ok = resolve_splits(
        _preset(tmp_path, train_ids=["11", "10"], val_ids=["13", "12", "14"]),
        _meta(labels=_LABELS, patient_ids=["a", "a", "b", "b", "b", "a"]),
    )
    assert s_ok.train_idx.tolist() == [0, 1] and s_ok.val_idx.tolist() == [2, 3, 4]

    patients = [b"7", b"2", b"2", b"4", b"10", b"6", b"5"]
    m_ov = replace(
        _meta(labels=np.ones((15, 2))), patient_ids=np.array(patients * 2 + [b"2"], dtype=object)
    )
    p_ov = _preset(
        tmp_path, train_ids=m_ov.exam_ids[:7], val_ids=m_ov.exam_ids[7:14], test_ids=["24"]
    )
    with pytest.raises(ValueError, match=r"6 patients.*\[b'10', b'2', b'4', b'5', b'6'\]"):
        resolve_splits(p_ov, m_ov)


def test_split_normal_draw_same_file_guard_and_scorable_exams(tmp_path: Path) -> None:
    train, val, test = draw_normal_split(20, 0)
    assert val.tolist() == [1, 18] and test.tolist() == [8, 19]
    assert np.sort(np.concatenate([train, val, test])).tolist() == list(range(20))
    assert not np.array_equal(test, draw_normal_split(20, 1)[2])

    meta = _meta(labels=_LABELS_20, patient_ids=["p"] * 20)
    splits = resolve_splits(_normal_preset(0), meta)
    expected = np.zeros(20, dtype=np.uint8)
    expected[train], expected[val], expected[test] = PART_TRAIN, PART_VAL, PART_TEST
    assert splits.record.name == "split_normal" and splits.record.part.tolist() == expected.tolist()

    h5 = write_current_hdf5(
        tmp_path / "train.h5", n_exams=20, label_names=tuple(_CLASSES), target_nodes=30
    )
    m_h5 = replace(read_hdf5_meta(h5), exam_labels=np.ones((20, 2), dtype=np.uint8))
    with pytest.raises(ValueError, match=r"18 selected exams .* train or val exams"):
        resolve_splits(
            _normal_preset(0).model_copy(
                update={"dataset_path": str(h5), "test_dataset_path": str(h5)}
            ),
            m_h5,
        )

    record = build_split_record(
        "split_normal", meta, train_idx=train, val_idx=val, test_part_idx=test
    )
    held_out = meta.exam_ids[test].tolist()
    assert _score(record, meta, exam_ids=held_out) == test.tolist()
    for part in (train, val):
        with pytest.raises(
            ValueError, match=r"1 selected exams .* train or val exams of split_normal"
        ):
            _score(record, meta, exam_ids=[*held_out, meta.exam_ids[part[0]]])
    other = _meta(labels=_LABELS_20, first_id=1000)
    assert _score(record, other) == list(range(20)) and _score(
        record, other, exam_ids=["1003", "1001"]
    ) == [1, 3]
    with pytest.raises(ValueError, match="not the training file"):
        _score(record, other, test_part=True)
    assert _score(None, meta) == list(range(20))
    with pytest.raises(ValueError, match="no split record"):
        _score(None, meta, test_part=True)
    with pytest.raises(ValueError, match="overlap"):
        build_split_record(
            "split_normal",
            meta,
            train_idx=train,
            val_idx=np.append(val, train[0]),
            test_part_idx=test,
        )

    patients = np.array([str(i) for i in range(40)])
    assert np.flatnonzero(patient_hash_val_mask(patients, val_fraction=0.2, seed=42)).tolist() == [
        2,
        11,
        17,
        25,
        26,
        27,
        32,
        36,
    ]
    rep = np.repeat(np.array([str(i) for i in range(50)]), 3)
    m_hash = patient_hash_val_mask(rep, val_fraction=0.3, seed=1).reshape(50, 3)
    assert m_hash.all(axis=1).sum() == m_hash.any(axis=1).sum()
