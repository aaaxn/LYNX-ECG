from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from cli.train import _apply_overrides, _parse_args
from config.train_models import load_train_preset
from training.loaders import build_loaders
from training.sampling import BlockShuffleSampler

pytestmark = pytest.mark.integration


def _baseline_preset_dict() -> dict:
    return {
        "run_name": "test_run",
        "dataset_path": "/tmp/none.h5",
        "test_dataset_path": "/tmp/none_test.h5",
        "split": "split_paper",
        "split_paths": {"split_paper": "/tmp/none_split.csv"},
        "results_dir": "results",
        "subgraph_representation": {
            "adjacency": "temporal_chain",
            "edge_attributes": "zero",
        },
        "model": {
            "hidden_channels": 32,
            "in_channels": 2,
            "edge_dim": 2,
            "beat_encoder": {
                "method": "gine",
                "layers": 2,
                "gine": {"mlp_hidden": 64},
            },
            "dropout": 0.1,
            "axial_layers": 1,
            "axial_lead_layers": 1,
            "axial_heads": 4,
            "head_hidden_multiplier": 0.5,
            "head_dropout": 0.04,
        },
        "optim": {
            "epochs": 1,
            "batch_size": 2,
            "lr": 1e-4,
            "weight_decay": 1e-5,
            "early_stop_patience": 1,
            "scheduler_patience": 1,
            "scheduler_factor": 0.5,
            "eval_val_every_epochs": 1,
            "grad_clip_norm": 1.0,
            "log_every_steps": 100,
            "num_workers": 0,
            "seed": 42,
        },
        "ddp": {"launcher": "single", "gpus": 1},
    }


def test_cli_overrides_applied(tmp_path):
    p = tmp_path / "x.json"
    with p.open("w") as f:
        json.dump(_baseline_preset_dict(), f)
    preset = load_train_preset(p)

    args = _parse_args(
        [
            "--config",
            str(p),
            "--dataset-path",
            "/data/other.h5",
            "--test-dataset-path",
            "/staged/test.h5",
            "--results-dir",
            "/staged/results",
            "--launcher",
            "ddp",
            "--gpus",
            "2",
            "--seed",
            "99",
        ]
    )
    out = _apply_overrides(preset, args)
    assert out.dataset_path == "/data/other.h5"
    assert out.test_dataset_path == "/staged/test.h5"
    assert out.results_dir == "/staged/results"
    assert out.ddp.launcher == "ddp"
    assert out.ddp.gpus == 2
    assert out.optim.seed == 99
    assert out.subgraph_representation.model_dump() == {
        "adjacency": "temporal_chain",
        "edge_attributes": "zero",
    }

    untouched = _apply_overrides(preset, _parse_args(["--config", str(p)]))
    assert untouched.test_dataset_path == "/tmp/none_test.h5"
    assert untouched.results_dir == "results"


def test_cli_world_size_mismatch_fails_before_loaders(tmp_path, monkeypatch):
    p = tmp_path / "x.json"
    payload = _baseline_preset_dict()
    payload["ddp"]["launcher"] = "ddp"
    payload["ddp"]["gpus"] = 2
    payload["dataset_path"] = str(tmp_path / "nope.h5")
    with p.open("w") as f:
        json.dump(payload, f)
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "4")

    reached = {"init_distributed": False}

    def spy_init_distributed():
        reached["init_distributed"] = True
        return True

    monkeypatch.setattr("cli.train.ddp.init_distributed", spy_init_distributed)

    from cli.train import main

    with pytest.raises(ValueError, match="world-size mismatch"):
        main(["--config", str(p), "--launcher", "ddp"])

    assert reached["init_distributed"] is False


def test_build_loaders_shards_eval_splits_without_duplicates(monkeypatch):

    class DummyDataset:
        def __init__(self, path, indices, num_leads, **_kwargs):
            self.indices = list(indices)

        def __len__(self):
            return len(self.indices)

    monkeypatch.setattr(
        "training.loaders.GraphIndexArrays",
        type("FakeGIA", (), {"from_hdf5": staticmethod(lambda _path, **_kwargs: object())}),
    )
    monkeypatch.setattr("training.loaders.ExamGraphDataset", DummyDataset)
    monkeypatch.setattr("training.loaders.ddp.world_size", lambda: 2)

    val_idx, test_idx = [3, 4, 5], [6, 7, 8]
    seen = {"val": [], "test": []}
    for rank in (0, 1):
        monkeypatch.setattr("training.loaders.ddp.rank", lambda rank=rank: rank)
        _train, val_loader, test_loader = build_loaders(
            dataset_path="/tmp/fake.h5",
            test_dataset_path="/tmp/fake.h5",
            num_leads=12,
            train_idx=[0, 1, 2],
            val_idx=val_idx,
            test_idx=test_idx,
            batch_size=2,
            num_workers=0,
            distributed=True,
            seed=123,
            device=torch.device("cpu"),
            shuffle_block_exams=2,
        )
        for split, loader in (("val", val_loader), ("test", test_loader)):
            seen[split].extend(loader.dataset.indices[i] for i in loader.sampler)

    assert sorted(seen["val"]) == val_idx
    assert sorted(seen["test"]) == test_idx


def _record_loaders(monkeypatch, labels: np.ndarray | None = None) -> list[dict]:
    created_loaders: list[dict] = []

    class DummyDataset:
        def __init__(
            self,
            path,
            indices,
            num_leads,
            *,
            arrays=None,
            symmetrize_edges=False,
            subgraph_representation=None,
            beat_timing=False,
            augment=None,
        ):
            self.indices = list(indices)
            if labels is not None:
                self.labels = labels if len(self.indices) == len(labels) else None

        def __len__(self):
            return len(self.indices)

    class DummyLoader:
        def __init__(self, dataset, **kwargs):
            created_loaders.append({"dataset": dataset, **kwargs})

    monkeypatch.setattr(
        "training.loaders.GraphIndexArrays",
        type("FakeGIA", (), {"from_hdf5": staticmethod(lambda _path, **_kwargs: object())}),
    )
    monkeypatch.setattr("training.loaders.ExamGraphDataset", DummyDataset)
    monkeypatch.setattr("training.loaders.exam_loader", DummyLoader)
    return created_loaders


def test_build_loaders_train_epoch_visits_every_train_exam_once(monkeypatch):
    created_loaders = _record_loaders(monkeypatch)

    train_idx = np.array([2, 3, 5, 7, 8, 9, 11], dtype=np.int64)
    build_loaders(
        dataset_path="/tmp/fake.h5",
        test_dataset_path="/tmp/fake.h5",
        num_leads=12,
        train_idx=train_idx,
        val_idx=np.array([0, 1], dtype=np.int64),
        test_idx=np.array([4, 6], dtype=np.int64),
        batch_size=2,
        num_workers=0,
        distributed=False,
        seed=42,
        device=torch.device("cpu"),
        shuffle_block_exams=3,
    )

    sampler = created_loaders[0]["sampler"]
    assert isinstance(sampler, BlockShuffleSampler)
    for epoch in (0, 1):
        sampler.set_epoch(epoch)
        assert sorted(sampler) == list(range(train_idx.size))
    assert created_loaders[1].get("shuffle") is False
    assert created_loaders[2].get("shuffle") is False
