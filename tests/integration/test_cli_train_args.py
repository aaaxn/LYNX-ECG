from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from cli.train import _apply_overrides, _parse_args, main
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
        "subgraph_representation": {"adjacency": "temporal_chain", "edge_attributes": "zero"},
        "model": {
            "hidden_channels": 32,
            "beat_encoder": {"layers": 2, "mlp_hidden": 64, "heads": 4},
            "axial_layers": 1,
            "axial_lead_layers": 1,
            "axial_heads": 4,
        },
        "optim": {"epochs": 1, "batch_size": 2, "num_workers": 0, "seed": 42},
        "ddp": {"launcher": "single", "gpus": 1},
    }


def test_cli_overrides_and_world_size_mismatch(tmp_path, monkeypatch) -> None:
    p = tmp_path / "x.json"
    p.write_text(json.dumps(_baseline_preset_dict()))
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
    assert (out.dataset_path, out.test_dataset_path, out.results_dir) == (
        "/data/other.h5",
        "/staged/test.h5",
        "/staged/results",
    )
    assert (out.ddp.launcher, out.ddp.gpus, out.optim.seed) == ("ddp", 2, 99)
    assert out.subgraph_representation.model_dump() == {
        "adjacency": "temporal_chain",
        "edge_attributes": "zero",
    }
    assert _apply_overrides(preset, _parse_args(["--config", str(p)])).results_dir == "results"

    payload = _baseline_preset_dict()
    payload["ddp"] = {"launcher": "ddp", "gpus": 2}
    payload["dataset_path"] = str(tmp_path / "nope.h5")
    p.write_text(json.dumps(payload))
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "4")
    reached = [False]
    monkeypatch.setattr(
        "cli.train.ddp.init_distributed", lambda: reached.__setitem__(0, True) or True
    )
    with pytest.raises(ValueError, match="world-size mismatch"):
        main(["--config", str(p), "--launcher", "ddp"])
    assert not reached[0]


def test_build_loaders_sharding_and_epoch_coverage(monkeypatch) -> None:
    class DummyDataset:
        def __init__(self, _path, indices, num_leads=12, **_kwargs):
            del num_leads
            self.indices = list(indices)

        def __len__(self):
            return len(self.indices)

    monkeypatch.setattr(
        "training.loaders.GraphIndexArrays",
        type("F", (), {"from_hdf5": staticmethod(lambda _p, **_k: object())}),
    )
    monkeypatch.setattr("training.loaders.ExamGraphDataset", DummyDataset)
    monkeypatch.setattr("training.loaders.ddp.world_size", lambda: 2)

    val_idx, test_idx = [3, 4, 5], [6, 7, 8]
    seen = {"val": [], "test": []}
    for rank in (0, 1):
        monkeypatch.setattr("training.loaders.ddp.rank", lambda rank=rank: rank)
        _, val_loader, test_loader = build_loaders(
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
    assert sorted(seen["val"]) == val_idx and sorted(seen["test"]) == test_idx

    created: list[dict] = []
    monkeypatch.setattr(
        "training.loaders.exam_loader", lambda ds, **kw: created.append({"dataset": ds, **kw}) or kw
    )
    train_idx = np.array([2, 3, 5, 7, 8, 9, 11], dtype=np.int64)
    build_loaders(
        dataset_path="/tmp/fake.h5",
        test_dataset_path="/tmp/fake.h5",
        num_leads=12,
        train_idx=train_idx,
        val_idx=np.array([0, 1]),
        test_idx=np.array([4, 6]),
        batch_size=2,
        num_workers=0,
        distributed=False,
        seed=42,
        device=torch.device("cpu"),
        shuffle_block_exams=3,
    )
    sampler = created[0]["sampler"]
    assert isinstance(sampler, BlockShuffleSampler)
    for epoch in (0, 1):
        sampler.set_epoch(epoch)
        assert sorted(sampler) == list(range(train_idx.size))
    assert created[1].get("shuffle") is False and created[2].get("shuffle") is False


def test_eval_shard_sampler_and_build_datasets_split_routing(monkeypatch) -> None:
    from pathlib import Path

    from config.train_models import SubgraphRepresentationConfig
    from training.loaders import EvalShardSampler, build_datasets

    for n, ws in ((7, 3), (8, 4), (2, 3)):
        shards = [list(EvalShardSampler(n, ws, r)) for r in range(ws)]
        flat = [i for sh in shards for i in sh]
        assert sorted(flat) == list(range(n)) and len(flat) == len(set(flat)) == n
        assert max(len(sh) for sh in shards) - min(len(sh) for sh in shards) <= 1

    rep = SubgraphRepresentationConfig(adjacency="temporal_chain", edge_attributes="zero")
    built: list[dict] = []

    class Rec:
        def __init__(
            self, path, indices, *, num_leads, arrays=None, subgraph_representation=None, **_kw
        ):
            built.append({"path": path, "arrays": arrays, "rep": subgraph_representation})

    cache: dict[str, object] = {}
    monkeypatch.setattr(
        "training.loaders.GraphIndexArrays",
        type(
            "F", (), {"from_hdf5": staticmethod(lambda p, **_k: cache.setdefault(str(p), object()))}
        ),
    )
    monkeypatch.setattr("training.loaders.ExamGraphDataset", Rec)
    build_datasets(
        dataset_path=Path("/tmp/main.h5"),
        num_leads=12,
        train_idx=[0],
        val_idx=[1],
        test_idx=[2],
        test_dataset_path=Path("/tmp/test.h5"),
        subgraph_representation=rep,
    )
    assert [b["path"] for b in built] == [
        Path("/tmp/main.h5"),
        Path("/tmp/main.h5"),
        Path("/tmp/test.h5"),
    ]
    assert built[0]["arrays"] is built[1]["arrays"] and built[2]["arrays"] is not built[0]["arrays"]
    assert all(b["rep"] is rep for b in built)
