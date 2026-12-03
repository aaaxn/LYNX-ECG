from __future__ import annotations

import pytest
import torch

from tests.unit.fixtures import OTHER_FILE_SPLIT_RECORD, MinimalBatch, MinimalModel
from training.hdf5_meta import DatasetFingerprint
from training.train import _evaluate

_FP_AB = DatasetFingerprint(
    num_classes=2,
    num_leads=2,
    class_names=["A", "B"],
    sampling_rate=500,
    node_feature_names=["amplitude", "t_norm_beat"],
    edge_attr_names=["delta_t", "delta_y"],
    amplitude_normalization=None,
    graph_type="natural",
    graph_x_axis="index",
    node_reduction={
        "method": "pip_anchored",
        "target_nodes": 30,
        "normalize_distance_axes": True,
    },
)

pytestmark = pytest.mark.unit


def test_evaluate_gathers_predictions_once_per_pass(monkeypatch):
    calls = {"gather": 0}

    def fake_all_gather_concat(tensor: torch.Tensor) -> torch.Tensor:
        calls["gather"] += 1
        return tensor.detach().cpu()

    monkeypatch.setattr("training.inference.ddp.all_gather_concat", fake_all_gather_concat)
    monkeypatch.setattr("training.inference.ddp.all_reduce_sum", lambda tensor: tensor)
    monkeypatch.setattr("training.inference.ddp.is_main_process", lambda: True)

    loader = [
        MinimalBatch(y=torch.tensor([1.0, 0.0])),
        MinimalBatch(y=torch.tensor([0.0, 1.0])),
    ]

    metrics, avg_loss, thresholds = _evaluate(
        MinimalModel(),
        loader,
        torch.device("cpu"),
        class_names=["A", "B"],
    )

    assert calls["gather"] == 2
    assert avg_loss > 0.0
    assert thresholds.shape == (2,)
    assert "f1/macro" in metrics


def test_train_survives_empty_train_loader(tmp_path, monkeypatch):
    from config.train_models import OptimConfig, SubgraphRepresentationConfig
    from training.train import train

    monkeypatch.setattr("training.inference.ddp.all_gather_concat", lambda t: t.detach().cpu())
    monkeypatch.setattr("training.inference.ddp.all_reduce_sum", lambda t: t)
    monkeypatch.setattr("training.inference.ddp.is_main_process", lambda: True)
    monkeypatch.setattr("training.train.ddp.is_main_process", lambda: True)
    monkeypatch.setattr("training.train.ddp.all_reduce_sum", lambda t: t)
    monkeypatch.setattr("training.train.ddp.is_distributed", lambda: False)

    result = train(
        model=MinimalModel(),
        train_loader=[],
        val_loader=[MinimalBatch(y=torch.tensor([1.0, 0.0]))],
        optim=OptimConfig(epochs=1, eval_val_every_epochs=1),
        class_names=["A", "B"],
        dataset_fingerprint=_FP_AB,
        device=torch.device("cpu"),
        ckpt_dir=tmp_path,
        train_criterion=torch.nn.BCEWithLogitsLoss(),
        subgraph_representation=SubgraphRepresentationConfig(),
        split_record=OTHER_FILE_SPLIT_RECORD,
    )

    assert result.epochs_completed == 1
