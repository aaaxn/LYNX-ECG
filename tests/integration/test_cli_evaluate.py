from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.optim.lr_scheduler import ReduceLROnPlateau

from cli.evaluate import main as evaluate_main
from config.models import DatasetConfig
from config.train_models import SubgraphRepresentationConfig
from dataset.records import ExamMetadata
from models.hier_model import LynxECGModel
from tests.fixtures.synthetic_graph_hdf5 import GraphRecord, write_exams
from tests.unit.fixtures import OTHER_FILE_SPLIT_RECORD
from training.checkpoint import save_checkpoint
from training.hdf5_meta import read_hdf5_meta

pytestmark = pytest.mark.integration

_CLASS_NAMES = ("NORM", "MI", "STTC", "CD", "HYP")
_NUM_LEADS = 2
_NUM_CLASSES = 5
_STORED_THRESHOLD = 0.4
_IN_CHANNELS = 2
_EDGE_DIM = 2


def _build_valid_dataset(path: Path) -> Path:
    cfg = DatasetConfig.model_validate(
        {
            "dataset_source": "ptbxl",
            "source_variant": "500hz",
            "sampling_rate": 500,
            "graph_leads": [0, 1],
            "node_reduction": {"method": "uniform", "uniform": {"target_nodes": 20}},
        }
    )
    label_variants = [
        np.array([1, 0, 0, 0, 0], dtype=np.uint8),
        np.array([0, 1, 0, 0, 0], dtype=np.uint8),
        np.array([0, 0, 1, 0, 0], dtype=np.uint8),
        np.array([0, 0, 0, 1, 0], dtype=np.uint8),
        np.array([0, 0, 0, 0, 1], dtype=np.uint8),
        np.array([1, 1, 0, 0, 0], dtype=np.uint8),
    ]
    exams = []
    for i, labels in enumerate(label_variants):
        exam_id = str(i + 1)
        graphs = []
        for lead in range(_NUM_LEADS):
            for b in range(3):
                start = 200 + b * 700
                end = start + 600
                rpeak = start + 300
                idx = np.linspace(start, end, 20).round().astype(np.int64)
                idx[0] = start
                idx[-1] = end
                idx[int(np.argmin(np.abs(idx - rpeak)))] = rpeak
                idx = np.unique(idx)
                node_t = ((idx - start) / 500.0).astype(np.float32)
                amplitude = np.linspace(-1, 1, idx.size).astype(np.float32)
                t_norm = node_t / max(float(node_t[-1]), 1e-12)
                node_x = np.column_stack([amplitude, t_norm]).astype(np.float32)
                edges = [(j, j + 1) for j in range(idx.size - 1)] + [(0, idx.size - 1)]
                ei_arr = np.asarray(edges, dtype=np.int64)
                ei = np.column_stack([ei_arr.min(1), ei_arr.max(1)]).T
                graphs.append(
                    GraphRecord(
                        exam_id=exam_id,
                        lead=lead,
                        beat_index=b,
                        boundary_type=1 if b == 0 else (2 if b == 2 else 0),
                        start_sample=start,
                        end_sample=end,
                        r_peak_sample=rpeak,
                        rpeak_polarity=1,
                        original_num_nodes=end - start + 1,
                        node_x=node_x,
                        node_t=node_t,
                        node_original_sample=idx,
                        edge_index=ei,
                    )
                )
        metadata = ExamMetadata(
            exam_id=exam_id,
            patient_id=f"p{exam_id}",
            strat_fold=1,
            labels=labels,
            label_names=_CLASS_NAMES,
            label_taxonomy="ptbxl_superclass_v1.0.3",
            source_sampling_rate=500,
        )
        exams.append((metadata, graphs))
    return write_exams(path, cfg, exams)


def _build_checkpoint(
    tmp_path: Path,
    h5_path: Path,
    *,
    subgraph_representation=None,
) -> Path:
    torch.manual_seed(0)
    model = LynxECGModel(
        num_classes=_NUM_CLASSES,
        num_leads=_NUM_LEADS,
        in_channels=_IN_CHANNELS,
        edge_dim=_EDGE_DIM,
        hidden_channels=16,
        beat_encoder_layers=2,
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
        thresholds=np.full(_NUM_CLASSES, _STORED_THRESHOLD, dtype=np.float64),
        class_names=list(_CLASS_NAMES),
        dataset_fingerprint=read_hdf5_meta(h5_path).fingerprint,
        symmetrize_edges=False,
        subgraph_representation=(
            subgraph_representation
            if subgraph_representation is not None
            else SubgraphRepresentationConfig()
        ),
        split_record=OTHER_FILE_SPLIT_RECORD,
    )
    return ckpt_path


def test_evaluate_cli_writes_json(tmp_path):
    h5 = _build_valid_dataset(tmp_path / "data.h5")
    ckpt = _build_checkpoint(tmp_path, h5)
    out = tmp_path / "metrics.json"

    code = evaluate_main(
        [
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
            "--output",
            str(out),
        ]
    )

    assert code == 0
    assert out.exists(), "JSON output file was not created"
    payload = json.loads(out.read_text())
    assert payload["threshold_mode"] == "fixed"
    assert payload["threshold"] == [0.5] * _NUM_CLASSES

    m = payload["metrics"]
    expected_positives = {"NORM": 2, "MI": 2, "STTC": 1, "CD": 1, "HYP": 1}
    for name, positives in expected_positives.items():
        counts = {k: m[f"confusion/{name}/{k}"] for k in ("tp", "fp", "fn", "tn")}
        assert counts["tp"] + counts["fn"] == positives, name
        assert sum(counts.values()) == 6, name
    for key in ("f1/macro", "brier/macro", "ece/macro"):
        assert 0.0 <= m[key] <= 1.0, key


def test_evaluate_cli_reconstructs_checkpointed_representation(tmp_path, monkeypatch):
    from config.train_models import SubgraphRepresentationConfig
    from training.dataset import ExamGraphDataset as RealDataset

    h5 = _build_valid_dataset(tmp_path / "data.h5")
    expected = {"adjacency": "temporal_chain", "edge_attributes": "zero"}
    ckpt = _build_checkpoint(
        tmp_path,
        h5,
        subgraph_representation=SubgraphRepresentationConfig.model_validate(expected),
    )
    observed = []

    class SpyDataset(RealDataset):
        def __init__(self, *args, subgraph_representation=None, **kwargs):
            observed.append(subgraph_representation)
            super().__init__(
                *args,
                subgraph_representation=subgraph_representation,
                **kwargs,
            )

    monkeypatch.setattr("training.inference.ExamGraphDataset", SpyDataset)

    code = evaluate_main(
        [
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
    )

    assert code == 0
    assert len(observed) == 1
    assert observed[0].model_dump() == expected


def test_evaluate_cli_per_class_val_uses_ckpt_thresholds(tmp_path):
    h5 = _build_valid_dataset(tmp_path / "data.h5")
    ckpt = _build_checkpoint(tmp_path, h5)
    out = tmp_path / "metrics.json"

    code = evaluate_main(
        [
            "--ckpt",
            str(ckpt),
            "--dataset",
            str(h5),
            "--threshold-mode",
            "per_class_val",
            "--device",
            "cpu",
            "--num-workers",
            "0",
            "--output",
            str(out),
        ]
    )

    assert code == 0
    payload = json.loads(out.read_text())
    assert payload["threshold_mode"] == "per_class_val"
    assert payload["threshold"] == pytest.approx([_STORED_THRESHOLD] * _NUM_CLASSES)


def test_evaluate_cli_exam_ids_scores_only_the_listed_exams(tmp_path):
    h5 = _build_valid_dataset(tmp_path / "data.h5")
    ckpt = _build_checkpoint(tmp_path, h5)
    meta = read_hdf5_meta(h5)
    chosen = [0, 3, 5]
    ids_file = tmp_path / "ids.txt"
    ids_file.write_text("\n".join(meta.exam_ids[i] for i in reversed(chosen)) + "\n")
    out = tmp_path / "metrics.json"
    common = ["--ckpt", str(ckpt), "--dataset", str(h5), "--threshold-mode", "fixed"]
    common += ["--device", "cpu", "--num-workers", "0"]

    assert evaluate_main([*common, "--exam-ids", str(ids_file), "--output", str(out)]) == 0
    payload = json.loads(out.read_text())
    assert payload["num_exams"] == len(chosen)
    m = payload["metrics"]
    positives = meta.exam_labels[chosen].sum(axis=0)
    for name, count in zip(_CLASS_NAMES, positives, strict=True):
        counts = {k: m[f"confusion/{name}/{k}"] for k in ("tp", "fp", "fn", "tn")}
        assert counts["tp"] + counts["fn"] == count, name
        assert sum(counts.values()) == len(chosen), name

    ids_file.write_text(f"{meta.exam_ids[0]}\nnot-an-exam\n")
    with pytest.raises(ValueError, match="not in"):
        evaluate_main([*common, "--exam-ids", str(ids_file)])
