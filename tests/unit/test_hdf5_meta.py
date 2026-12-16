from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import h5py
import numpy as np
import pytest

from config.train_models import ModelConfig
from tests.fixtures.synthetic_graph_hdf5 import build_tiny_hdf5
from training.hdf5_meta import (
    HDF5Meta,
    assert_model_meta_compatible,
    assert_test_meta_compatible,
    read_hdf5_meta,
    require_compatible_dataset,
)

pytestmark = [pytest.mark.unit]

_DEFAULT_REDUCTION = {
    "method": "vw_pip",
    "target_nodes": 20,
    "pip_steps": 3,
    "metric": "l2",
    "protect_p_t": True,
    "max_gap_ms": None,
}
_DEFAULT_COMPACT = {
    "storage_format": "compact_nodes_v2",
    "amplitude_quant_scale": 256,
    "rpeak_detection_method": "global_vcg",
    "post_r_fraction": 0.5,
    "graph_leads": [0, 1],
}


def _meta(**overrides) -> HDF5Meta:
    num_classes = overrides.pop("num_classes", 2)
    base = {
        "num_classes": num_classes,
        "num_leads": 2,
        "class_names": ["ClassA", "ClassB"][:num_classes],
        "strat_fold": None,
        "exam_labels": np.zeros((1, num_classes), dtype=np.uint8),
        "sampling_rate": 500,
        "total_exams": 1,
        "total_graphs": 1,
        "exam_ids": np.array(["0"]),
        "patient_ids": None,
        "node_feature_names": ["amplitude", "t_norm_beat"],
        "edge_attr_names": ["delta_t", "delta_y"],
        "amplitude_normalization": None,
        "graph_type": "natural",
        "graph_x_axis": "time_int",
        "node_reduction": dict(_DEFAULT_REDUCTION),
        "compact_v2_spec": dict(_DEFAULT_COMPACT),
    }
    base.update(overrides)
    return HDF5Meta(**base)


def test_read_hdf5_meta_returns_typed_fields_and_optional_patient_ids(tmp_path: Path) -> None:
    h5_path = Path(build_tiny_hdf5(tmp_path))
    meta = read_hdf5_meta(h5_path)
    assert isinstance(meta, HDF5Meta)
    assert meta.num_classes == 5 and meta.num_leads == 2
    assert meta.sampling_rate == 500 and meta.total_exams == 3 and meta.total_graphs == 18
    assert meta.exam_labels.shape == (3, 5) and meta.exam_labels.dtype == np.uint8
    assert meta.strat_fold is not None and meta.patient_ids is not None
    assert meta.node_feature_names == ["amplitude", "t_norm_beat"]
    assert meta.edge_attr_names == ["delta_t", "delta_y"]
    assert meta.graph_x_axis == "time_int"
    assert meta.compact_v2_spec["amplitude_quant_scale"] == 256

    with h5py.File(h5_path, "r+") as h5:
        del h5["exam_patient_id"]
    assert read_hdf5_meta(h5_path).patient_ids is None


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ("nonbinary", "binary"),
        ("duplicate_names", "unique"),
        ("empty_taxonomy", "taxonomy"),
        ("rank", r"expected \(3, 5\)"),
        ("rows", r"expected \(3, 5\)"),
    ],
)
def test_read_hdf5_meta_rejects_malformed_label_contract(
    tmp_path: Path, mutation: str, message: str
) -> None:
    h5_path = Path(build_tiny_hdf5(tmp_path))
    with h5py.File(h5_path, "r+") as h5:
        if mutation == "nonbinary":
            h5["exam_labels"][0, 0] = 2
        elif mutation == "duplicate_names":
            h5.attrs["exam_label_names"] = ["A", "A", "C", "D", "E"]
        elif mutation == "empty_taxonomy":
            h5.attrs["exam_label_taxonomy"] = ""
        else:
            data = np.asarray(h5["exam_labels"])
            del h5["exam_labels"]
            h5.create_dataset("exam_labels", data=data[:, 0] if mutation == "rank" else data[:-1])
    with pytest.raises(ValueError, match=message):
        read_hdf5_meta(h5_path)


@pytest.mark.parametrize(
    ("name", "wrong_dtype"), [("node_y_q", np.int32), ("exam_beat_ptr", np.int32)]
)
def test_read_hdf5_meta_rejects_wrong_dataset_dtype(
    tmp_path: Path, name: str, wrong_dtype: type[np.generic]
) -> None:
    h5_path = Path(build_tiny_hdf5(tmp_path))
    with h5py.File(h5_path, "r+") as h5:
        data = h5[name][()]
        del h5[name]
        h5.create_dataset(name, data=data.astype(wrong_dtype))
    with pytest.raises(ValueError, match=f"{name} dtype="):
        read_hdf5_meta(h5_path)


@pytest.mark.parametrize(
    ("field", "reference", "candidate", "message"),
    [
        ("num_classes", 2, 3, "classes"),
        ("class_names", ["RBBB", "LBBB"], ["LBBB", "RBBB"], "label names"),
        ("num_leads", 12, 8, "leads"),
        ("sampling_rate", 500, 100, "sampling_rate"),
        ("amplitude_normalization", "p95_lead_median", None, "amplitude_normalization"),
        (
            "node_reduction",
            {**_DEFAULT_REDUCTION, "target_nodes": 20},
            {**_DEFAULT_REDUCTION, "target_nodes": 16},
            "node_reduction",
        ),
        (
            "compact_v2_spec",
            {**_DEFAULT_COMPACT, "post_r_fraction": 0.5},
            {**_DEFAULT_COMPACT, "post_r_fraction": 0.55},
            "compact_v2_spec",
        ),
    ],
)
def test_assert_test_meta_rejects_provenance_mismatch(field, reference, candidate, message) -> None:
    with pytest.raises(ValueError, match=message):
        assert_test_meta_compatible(_meta(**{field: reference}), _meta(**{field: candidate}))


def test_assert_model_meta_compatible_rejects_channel_and_edge_mismatches() -> None:
    with pytest.raises(ValueError, match=r"in_channels=2.*3 node features"):
        assert_model_meta_compatible(ModelConfig(), _meta(node_feature_names=["a", "b", "c"]))
    with pytest.raises(ValueError, match=r"edge_dim=2.*1 edge attrs"):
        assert_model_meta_compatible(ModelConfig(), _meta(edge_attr_names=["delta_t"]))


def test_require_compatible_dataset_contracts(tmp_path: Path) -> None:
    h5_path = Path(build_tiny_hdf5(tmp_path))
    meta = read_hdf5_meta(h5_path)
    fp = asdict(meta.fingerprint)
    state = {"dataset_fingerprint": fp, "class_names": list(meta.class_names)}

    assert require_compatible_dataset(state, h5_path).class_names == meta.class_names
    with pytest.raises(ValueError, match="dataset_fingerprint"):
        require_compatible_dataset({"class_names": list(meta.class_names)}, h5_path)
    with pytest.raises(ValueError, match="malformed"):
        require_compatible_dataset({**state, "dataset_fingerprint": {**fp, "extra": 1}}, h5_path)
    with pytest.raises(ValueError, match="sampling_rate"):
        require_compatible_dataset(
            {**state, "dataset_fingerprint": {**fp, "sampling_rate": 100}}, h5_path
        )
    with pytest.raises(ValueError, match="class_names"):
        require_compatible_dataset(
            {**state, "class_names": list(reversed(meta.class_names))}, h5_path
        )


def test_read_hdf5_meta_rejects_incomplete_or_contradicting_config(tmp_path: Path) -> None:
    h5_path = Path(build_tiny_hdf5(tmp_path))
    with h5py.File(h5_path, "r+") as h5:
        h5.attrs["target_nodes"] = 999
    with pytest.raises(ValueError, match="target_nodes"):
        read_hdf5_meta(h5_path)

    h5_bad = Path(build_tiny_hdf5(tmp_path / "bad"))
    with h5py.File(h5_bad, "r+") as h5:
        cfg = json.loads(str(h5.attrs["config_json"]))
        del cfg["graph"]["x_axis"]
        h5.attrs["config_json"] = json.dumps(cfg)
    with pytest.raises(ValueError, match="config_json"):
        read_hdf5_meta(h5_bad)
