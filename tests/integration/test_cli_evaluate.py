from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.optim.lr_scheduler import ReduceLROnPlateau

from cli.evaluate import main as evaluate_main
from config.train_models import SubgraphRepresentationConfig
from models.hier_model import LynxECGModel
from tests.fixtures.synthetic_graph_hdf5 import write_current_hdf5
from tests.unit.fixtures import OTHER_FILE_SPLIT_RECORD
from training.checkpoint import save_checkpoint
from training.hdf5_meta import read_hdf5_meta

pytestmark = pytest.mark.integration

_CLASS_NAMES = ("NORM", "MI", "STTC", "CD", "HYP")
_STORED_THRESHOLD = 0.4


def _build_checkpoint(
    tmp_path: Path,
    h5_path: Path,
    *,
    subgraph_representation: SubgraphRepresentationConfig | None = None,
) -> Path:
    torch.manual_seed(0)
    model = LynxECGModel(
        num_classes=len(_CLASS_NAMES),
        num_leads=2,
        hidden_channels=16,
        beat_encoder_layers=1,
        beat_encoder_mlp_hidden=32,
        beat_encoder_heads=2,
        axial_heads=2,
    )
    optimizer = torch.optim.AdamW(model.parameters())
    scheduler = ReduceLROnPlateau(optimizer, mode="max")
    ckpt_path = tmp_path / "ckpt.pt"
    save_checkpoint(
        ckpt_path,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        epoch=3,
        metric_dict={"f1/macro": 0.42},
        thresholds=np.full(len(_CLASS_NAMES), _STORED_THRESHOLD, dtype=np.float64),
        class_names=list(_CLASS_NAMES),
        dataset_fingerprint=read_hdf5_meta(h5_path).fingerprint,
        subgraph_representation=subgraph_representation or SubgraphRepresentationConfig(),
        split_record=OTHER_FILE_SPLIT_RECORD,
    )
    return ckpt_path


def test_evaluate_cli_writes_json_and_uses_val_thresholds(tmp_path):
    h5 = write_current_hdf5(tmp_path / "data.h5", n_exams=6, label_names=_CLASS_NAMES)
    ckpt = _build_checkpoint(tmp_path, h5)
    out = tmp_path / "metrics.json"
    common = ["--ckpt", str(ckpt), "--dataset", str(h5), "--device", "cpu", "--num-workers", "0"]

    assert evaluate_main([*common, "--threshold-mode", "fixed", "--output", str(out)]) == 0
    payload = json.loads(out.read_text())
    assert payload["threshold_mode"] == "fixed" and payload["threshold"] == [0.5] * 5
    for key in ("f1/macro", "brier/macro", "ece/macro"):
        assert 0.0 <= payload["metrics"][key] <= 1.0

    assert evaluate_main([*common, "--threshold-mode", "per_class_val", "--output", str(out)]) == 0
    payload = json.loads(out.read_text())
    assert payload["threshold"] == pytest.approx([_STORED_THRESHOLD] * 5)


def test_evaluate_cli_reconstructs_representation_and_exam_ids(tmp_path, monkeypatch):
    from training.dataset import ExamGraphDataset as RealDataset

    h5 = write_current_hdf5(tmp_path / "data.h5", n_exams=6, label_names=_CLASS_NAMES)
    expected = {"adjacency": "temporal_chain", "edge_attributes": "zero"}
    ckpt = _build_checkpoint(
        tmp_path, h5, subgraph_representation=SubgraphRepresentationConfig.model_validate(expected)
    )
    observed = []

    class SpyDataset(RealDataset):
        def __init__(self, *args, subgraph_representation=None, **kwargs):
            observed.append(subgraph_representation)
            super().__init__(*args, subgraph_representation=subgraph_representation, **kwargs)

    monkeypatch.setattr("training.inference.ExamGraphDataset", SpyDataset)
    common = [
        "--ckpt",
        str(ckpt),
        "--dataset",
        str(h5),
        "--threshold-mode",
        "fixed",
        "--device",
        "cpu",
        "--num-workers",
        "0",
    ]
    assert evaluate_main(common) == 0
    assert len(observed) == 1 and observed[0].model_dump() == expected

    meta = read_hdf5_meta(h5)
    ids_file = tmp_path / "ids.txt"
    ids_file.write_text("\n".join(meta.exam_ids[[5, 3, 0]]) + "\n")
    out = tmp_path / "subset.json"
    assert evaluate_main([*common, "--exam-ids", str(ids_file), "--output", str(out)]) == 0
    assert json.loads(out.read_text())["num_exams"] == 3

    ids_file.write_text(f"{meta.exam_ids[0]}\nnot-an-exam\n")
    with pytest.raises(ValueError, match="not in"):
        evaluate_main([*common, "--exam-ids", str(ids_file)])
