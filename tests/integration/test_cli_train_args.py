from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from cli.train import _apply_overrides, _parse_args
from config.train_models import SamplingConfig, load_train_preset
from training.loaders import build_loaders
from training.sampling import BlockShuffleSampler, DynamicPosNegSampler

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
            "gatv2_heads": 4,
            "gatv2_layers": 1,
            "gatv2_max_edge_step": 1,
            "gatv2_edge_step_mode": "signed",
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


def test_cli_launcher_ddp_relaunches_under_torchrun(tmp_path, monkeypatch):
    p = tmp_path / "x.json"
    payload = _baseline_preset_dict()
    payload["ddp"]["launcher"] = "ddp"
    payload["ddp"]["gpus"] = 2
    payload["dataset_path"] = str(tmp_path / "nope.h5")
    with p.open("w") as f:
        json.dump(payload, f)
    monkeypatch.delenv("RANK", raising=False)
    monkeypatch.delenv("WORLD_SIZE", raising=False)

    captured: dict = {}

    def fake_execvpe(file, argv, env):
        captured["file"] = file
        captured["argv"] = list(argv)
        captured["cuda"] = env.get("CUDA_VISIBLE_DEVICES")
        raise SystemExit(0)

    monkeypatch.setattr("cli.train.os.execvpe", fake_execvpe)

    from cli.train import main

    with pytest.raises(SystemExit):
        main(["--config", str(p), "--launcher", "ddp", "--gpus", "2", "--ddp-devices", " 0 , 1 "])

    assert captured["file"] == "torchrun"
    assert captured["argv"][:2] == ["torchrun", "--nproc_per_node=2"]
    assert captured["argv"][2:4] == ["-m", "cli.train"]
    launcher_at = captured["argv"].index("--launcher")
    assert captured["argv"][launcher_at + 1] == "ddp"
    assert captured["cuda"] == "0,1"


def test_cli_already_under_torchrun_does_not_relaunch(tmp_path, monkeypatch):
    p = tmp_path / "x.json"
    payload = _baseline_preset_dict()
    payload["ddp"]["launcher"] = "ddp"
    payload["ddp"]["gpus"] = 2
    payload["dataset_path"] = str(tmp_path / "nope.h5")
    with p.open("w") as f:
        json.dump(payload, f)
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "2")

    called = {"execvpe": False, "init_distributed": False}

    def fake_execvpe(*a, **kw):
        called["execvpe"] = True

    def spy_init_distributed():
        called["init_distributed"] = True
        return True

    monkeypatch.setattr("cli.train.os.execvpe", fake_execvpe)
    monkeypatch.setattr("cli.train.ddp.init_distributed", spy_init_distributed)

    from cli.train import main

    with pytest.raises((FileNotFoundError, OSError)):
        main(["--config", str(p), "--launcher", "ddp"])

    assert called["execvpe"] is False
    assert called["init_distributed"] is True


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


def test_cli_ddp_devices_cardinality_mismatch_fails_before_exec(tmp_path, monkeypatch):
    p = tmp_path / "x.json"
    payload = _baseline_preset_dict()
    payload["ddp"]["launcher"] = "ddp"
    payload["ddp"]["gpus"] = 2
    payload["dataset_path"] = str(tmp_path / "nope.h5")
    with p.open("w") as f:
        json.dump(payload, f)
    monkeypatch.delenv("RANK", raising=False)
    monkeypatch.delenv("WORLD_SIZE", raising=False)

    called = {"execvpe": False}

    def fake_execvpe(*a, **kw):
        called["execvpe"] = True

    monkeypatch.setattr("cli.train.os.execvpe", fake_execvpe)

    from cli.train import main

    with pytest.raises(ValueError, match="ddp-devices lists 3 device"):
        main(["--config", str(p), "--launcher", "ddp", "--gpus", "2", "--ddp-devices", "0,1,2"])

    assert called["execvpe"] is False


def test_cli_ddp_devices_duplicate_fails_before_exec(tmp_path, monkeypatch):
    p = tmp_path / "x.json"
    payload = _baseline_preset_dict()
    payload["ddp"]["launcher"] = "ddp"
    payload["ddp"]["gpus"] = 2
    payload["dataset_path"] = str(tmp_path / "nope.h5")
    with p.open("w") as f:
        json.dump(payload, f)
    monkeypatch.delenv("RANK", raising=False)
    monkeypatch.delenv("WORLD_SIZE", raising=False)

    called = {"execvpe": False}

    def fake_execvpe(*a, **kw):
        called["execvpe"] = True

    monkeypatch.setattr("cli.train.os.execvpe", fake_execvpe)

    from cli.train import main

    with pytest.raises(ValueError, match="duplicate device ids"):
        main(["--config", str(p), "--launcher", "ddp", "--gpus", "2", "--ddp-devices", "0,0"])

    assert called["execvpe"] is False


def test_cli_ddp_devices_empty_token_fails_before_exec(tmp_path, monkeypatch):
    p = tmp_path / "x.json"
    payload = _baseline_preset_dict()
    payload["ddp"]["launcher"] = "ddp"
    payload["ddp"]["gpus"] = 2
    payload["dataset_path"] = str(tmp_path / "nope.h5")
    with p.open("w") as f:
        json.dump(payload, f)
    monkeypatch.delenv("RANK", raising=False)
    monkeypatch.delenv("WORLD_SIZE", raising=False)

    called = {"execvpe": False}

    def fake_execvpe(*a, **kw):
        called["execvpe"] = True

    monkeypatch.setattr("cli.train.os.execvpe", fake_execvpe)

    from cli.train import main

    with pytest.raises(ValueError, match="empty device id"):
        main(["--config", str(p), "--launcher", "ddp", "--gpus", "2", "--ddp-devices", "0,,1"])

    assert called["execvpe"] is False


def test_pydantic_heads_divide_hidden():
    from config.train_models import ModelConfig

    with pytest.raises(Exception, match="divisible"):
        ModelConfig.model_validate({"hidden_channels": 33, "gatv2_heads": 4})


def test_build_loaders_shards_eval_splits_without_duplicates(monkeypatch):
    """DDP val/test loaders give each exam to exactly one rank, with no padding
    duplicates, so all-gathered eval predictions score every exam once."""

    class DummyDataset:
        def __init__(self, path, indices, num_leads, **_kwargs):
            self.indices = list(indices)

        def __len__(self):
            return len(self.indices)

    monkeypatch.setattr(
        "training.loaders.GraphIndexArrays",
        type("FakeGIA", (), {"from_hdf5": staticmethod(lambda _path: object())}),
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


def test_build_loaders_train_epoch_visits_every_train_exam_once(monkeypatch):
    """Natural sampling: one train epoch is a permutation of every train exam.

    Positives and negatives keep their natural prevalence because no exam is
    dropped or repeated; val/test loaders keep their unshuffled order.
    """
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
        ):
            self.indices = list(indices)

        def __len__(self):
            return len(self.indices)

    class DummyLoader:
        def __init__(self, dataset, **kwargs):
            created_loaders.append({"dataset": dataset, **kwargs})

    monkeypatch.setattr(
        "training.loaders.GraphIndexArrays",
        type("FakeGIA", (), {"from_hdf5": staticmethod(lambda _path: object())}),
    )
    monkeypatch.setattr("training.loaders.ExamGraphDataset", DummyDataset)
    monkeypatch.setattr("training.loaders.exam_loader", DummyLoader)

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


def test_build_loaders_dynamic_epoch_holds_every_positive_and_fresh_negatives(monkeypatch):
    """Dynamic sampling: each rank's epoch shard comes from all positives + n_neg negatives.

    The two DDP ranks together cover the epoch, and a new epoch draws a new
    negative sample.
    """
    labels = np.zeros((40, 2), dtype=np.uint8)
    labels[:6, 0] = 1
    labels[4:9, 1] = 1
    positives = set(range(9))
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
        ):
            self.indices = list(indices)
            self.labels = labels if len(self.indices) == len(labels) else None

        def __len__(self):
            return len(self.indices)

    class DummyLoader:
        def __init__(self, dataset, **kwargs):
            created_loaders.append({"dataset": dataset, **kwargs})

    monkeypatch.setattr(
        "training.loaders.GraphIndexArrays",
        type("FakeGIA", (), {"from_hdf5": staticmethod(lambda _path: object())}),
    )
    monkeypatch.setattr("training.loaders.ExamGraphDataset", DummyDataset)
    monkeypatch.setattr("training.loaders.EvalShardSampler", lambda *a: None)
    monkeypatch.setattr("training.loaders.exam_loader", DummyLoader)
    monkeypatch.setattr("training.loaders.ddp.world_size", lambda: 2)

    epochs: dict[int, list[int]] = {0: [], 1: []}
    for rank in (0, 1):
        monkeypatch.setattr("training.loaders.ddp.rank", lambda rank=rank: rank)
        created_loaders.clear()
        build_loaders(
            dataset_path="/tmp/fake.h5",
            test_dataset_path="/tmp/fake.h5",
            num_leads=12,
            train_idx=np.arange(40, dtype=np.int64),
            val_idx=np.array([40, 41], dtype=np.int64),
            test_idx=np.array([42, 43], dtype=np.int64),
            batch_size=2,
            num_workers=0,
            distributed=True,
            seed=42,
            device=torch.device("cpu"),
            sampling=SamplingConfig(mode="dynamic_pos_neg", n_neg=11),
        )
        sampler = created_loaders[0]["sampler"]
        assert isinstance(sampler, DynamicPosNegSampler)
        assert len(sampler) == 10
        for epoch in epochs:
            sampler.set_epoch(epoch)
            epochs[epoch].extend(sampler)

    for epoch_positions in epochs.values():
        assert len(epoch_positions) == len(set(epoch_positions)) == 20
        assert positives <= set(epoch_positions)
    assert set(epochs[0]) != set(epochs[1])
