from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from training.hdf5_meta import HDF5Meta

pytestmark = pytest.mark.unit


def _roc_meta() -> HDF5Meta:
    return HDF5Meta(
        num_classes=1,
        num_leads=1,
        class_names=["A"],
        strat_fold=None,
        exam_labels=np.array([[0], [1]], dtype=np.uint8),
        sampling_rate=300,
        total_exams=2,
        total_graphs=2,
        exam_ids=np.array(["0", "1"]),
        patient_ids=None,
        node_feature_names=["amplitude", "time"],
        edge_attr_names=[],
        graph_type="natural",
        graph_x_axis="index",
        node_reduction={"type": "turning_points"},
    )


def test_graph_cohort_export_accepts_symmetrized_checkpoint(tmp_path: Path, monkeypatch) -> None:
    import export_graph_prediction_cohort as exporter
    import h5py

    dataset = tmp_path / "dataset.h5"
    output = tmp_path / "cohort.npz"
    checkpoint = tmp_path / "model.pt"
    checkpoint.touch()
    with h5py.File(dataset, "w") as h5:
        h5.create_dataset("exam_id", data=np.asarray(["e1", "e2"], dtype=h5py.string_dtype()))

    meta = _roc_meta()
    result = SimpleNamespace(
        meta=meta,
        predictions=SimpleNamespace(
            labels=np.array([[0], [1]], dtype=np.uint8),
            logits=np.array([[-1.0], [1.0]], dtype=np.float32),
        ),
        checkpoint_sha256="a" * 64,
        state={"epoch": 3, "symmetrize_edges": True, "thresholds": [0.4]},
    )
    inference_kwargs: list[dict[str, object]] = []

    def fake_predict(*_args, **kwargs):
        inference_kwargs.append(kwargs)
        return result

    monkeypatch.setattr(exporter, "resolve_device", lambda _requested: "cpu")
    monkeypatch.setattr(exporter, "load_checkpoint_and_predict", fake_predict)
    monkeypatch.setattr(
        exporter,
        "write_paired_prediction_cohort",
        lambda *_args, **_kwargs: SimpleNamespace(
            dataset="Tiny",
            seeds=(7,),
            ids=np.asarray(["e1", "e2"]),
        ),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "export_graph_prediction_cohort.py",
            "--dataset",
            str(dataset),
            "--dataset-name",
            "Tiny",
            "--checkpoint",
            f"7={checkpoint}",
            "--output",
            str(output),
        ],
    )

    exporter.main()

    assert len(inference_kwargs) == 1
    assert inference_kwargs[0]["allow_legacy_numpy_thresholds"] is False
