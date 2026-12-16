from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from torch.optim.lr_scheduler import ReduceLROnPlateau

from config.train_models import SubgraphRepresentationConfig
from models.hier_model import LynxECGModel
from tests.fixtures.synthetic_graph_hdf5 import write_current_hdf5
from tests.unit.fixtures import OTHER_FILE_SPLIT_RECORD
from training.checkpoint import reconstruct_model_from_ckpt, save_checkpoint
from training.hdf5_meta import read_hdf5_meta
from training.inference import (
    CheckpointPredictions,
    load_checkpoint_and_dataset,
    load_checkpoint_and_predict,
    predict_on_dataset,
)

pytestmark = pytest.mark.integration

_CLASS_NAMES = ("NORM", "MI", "STTC")


def _build_checkpoint(ckpt_path: Path, h5_path: Path) -> LynxECGModel:
    torch.manual_seed(0)
    model = LynxECGModel(
        num_classes=3,
        num_leads=2,
        hidden_channels=16,
        beat_encoder_layers=1,
        beat_encoder_mlp_hidden=32,
        beat_encoder_heads=2,
        axial_heads=2,
    )
    opt = torch.optim.AdamW(model.parameters())
    sched = ReduceLROnPlateau(opt, mode="max")
    save_checkpoint(
        ckpt_path,
        model=model,
        optimizer=opt,
        scheduler=sched,
        epoch=1,
        metric_dict={"f1/macro": 0.5},
        thresholds=np.full(3, 0.5, dtype=np.float64),
        class_names=list(_CLASS_NAMES),
        dataset_fingerprint=read_hdf5_meta(h5_path).fingerprint,
        subgraph_representation=SubgraphRepresentationConfig(
            adjacency="temporal_chain", edge_attributes="zero"
        ),
        split_record=OTHER_FILE_SPLIT_RECORD,
    )
    return model


def test_load_checkpoint_and_predict_and_reuse(tmp_path):
    h5_a = write_current_hdf5(tmp_path / "a.h5", n_exams=6, label_names=_CLASS_NAMES, n_beats=2)
    h5_b = write_current_hdf5(tmp_path / "b.h5", n_exams=4, label_names=_CLASS_NAMES, n_beats=2)
    ckpt = tmp_path / "ckpt.pt"
    _build_checkpoint(ckpt, h5_a)
    device = torch.device("cpu")

    result = load_checkpoint_and_predict(ckpt, h5_a, device, batch_size=4, num_workers=0)
    assert isinstance(result, CheckpointPredictions)
    assert result.predictions.logits.shape == (6, 3)
    assert np.isfinite(result.predictions.logits).all()

    model, state = reconstruct_model_from_ckpt(ckpt, device=device)
    _, preds_b = predict_on_dataset(model, state, h5_b, device, batch_size=4, num_workers=0)
    np.testing.assert_allclose(result.predictions.logits[:4], preds_b.logits, atol=1e-5)

    with load_checkpoint_and_dataset(ckpt, h5_a, device) as bundle:
        assert bundle.dataset.subgraph_representation.model_dump() == {
            "adjacency": "temporal_chain",
            "edge_attributes": "zero",
        }
        item = bundle.dataset[0]
        assert item.edge_index.size(1) == item.x.size(0) - 4
        assert torch.count_nonzero(item.edge_attr).item() == 0
