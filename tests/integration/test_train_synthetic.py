from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch

from config.train_models import (
    BeatEncoderConfig,
    ModelConfig,
    OptimConfig,
    SubgraphRepresentationConfig,
)
from tests.fixtures.synthetic_graph_hdf5 import (
    make_compact_exam,
    make_exam_metadata,
    tiny_dataset_config,
    write_exams,
)
from tests.unit.fixtures import OTHER_FILE_SPLIT_RECORD
from training.checkpoint import reconstruct_model_from_ckpt
from training.hdf5_meta import DatasetFingerprint, read_hdf5_meta
from training.loaders import build_loaders
from training.train import TrainResult, train

pytestmark = pytest.mark.integration

CLASS_NAMES = ("NORM", "MI")
TRAIN_IDX = np.arange(6, dtype=np.int64)
VAL_IDX = np.arange(6, 8, dtype=np.int64)


def _build_synthetic_h5(tmp_path: Path) -> Path:
    cfg = tiny_dataset_config()
    exams = [
        (
            make_exam_metadata(
                f"E{i:03d}",
                i % 2,
                1 if i < 6 else 9,
                label_names=CLASS_NAMES,
                label_taxonomy="synthetic_v1",
            ),
            make_compact_exam(exam_id=f"E{i:03d}", n_leads=2, n_beats=3, n_nodes=8),
        )
        for i in range(8)
    ]
    return write_exams(tmp_path / "synthetic_train.h5", cfg, exams)


def test_train_two_epochs_synthetic(tmp_path):
    h5_path = _build_synthetic_h5(tmp_path)
    meta = read_hdf5_meta(h5_path)
    representation = SubgraphRepresentationConfig(
        adjacency="dual_visibility", edge_attributes="derived"
    )
    torch.manual_seed(42)
    model = ModelConfig(
        hidden_channels=16,
        beat_encoder=BeatEncoderConfig(layers=1, mlp_hidden=16, heads=2),
        axial_layers=1,
        axial_lead_layers=1,
        axial_heads=2,
    ).build(num_classes=2, num_leads=2)

    train_loader, val_loader, _ = build_loaders(
        dataset_path=h5_path,
        num_leads=meta.num_leads,
        train_idx=TRAIN_IDX,
        val_idx=VAL_IDX,
        test_idx=VAL_IDX,
        batch_size=2,
        num_workers=0,
        distributed=False,
        seed=42,
        device=torch.device("cpu"),
        test_dataset_path=h5_path,
        subgraph_representation=representation,
    )
    optim = OptimConfig(
        epochs=2,
        batch_size=2,
        num_workers=0,
        compile=False,
        lr=1e-3,
        schedule="plateau",
        eval_val_every_epochs=1,
        log_every_steps=1000,
        early_stop_patience=10,
        seed=42,
    )
    ckpt_dir = tmp_path / "ckpt"
    result = train(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optim=optim,
        class_names=meta.class_names,
        dataset_fingerprint=meta.fingerprint,
        device=torch.device("cpu"),
        ckpt_dir=ckpt_dir,
        subgraph_representation=representation,
        split_record=OTHER_FILE_SPLIT_RECORD,
    )

    assert isinstance(result, TrainResult)
    assert math.isfinite(result.best_f1_val) and 0.0 <= result.best_f1_val <= 1.0
    assert math.isfinite(result.best_pr_auc_val) and 0.0 <= result.best_pr_auc_val <= 1.0
    assert result.epochs_completed in (1, 2)
    reconstructed, state = reconstruct_model_from_ckpt(ckpt_dir / "best_f1_val.pt")
    assert reconstructed.hparams == model.hparams
    assert DatasetFingerprint(**state["dataset_fingerprint"]) == meta.fingerprint
    assert state["subgraph_representation"] == representation.model_dump()
