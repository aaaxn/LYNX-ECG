from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from lynx_ecg.config.training import OptimConfig
from lynx_ecg.training.checkpoint import Checkpoint, TrainingData, save_checkpoint
from lynx_ecg.training.graph_file import GraphFile
from lynx_ecg.training.loop import build_optimizer, build_scheduler, require_resumable
from tests.fixtures.training import (
    CHAIN,
    CPU,
    DUAL,
    split_of,
    tiny_model,
    write_checkpoint,
    write_graph_file,
)

pytestmark = pytest.mark.unit


@pytest.fixture(scope="module")
def file(tmp_path_factory) -> GraphFile:
    return write_graph_file(tmp_path_factory.mktemp("checkpoint") / "train.h5")


def _change(path: Path, **changes) -> Path:
    """Rewrite entries of a checkpoint. ``None`` removes one, ``model_hparams`` adds options."""
    state = torch.load(path, weights_only=True)
    state["model_hparams"] |= changes.pop("model_hparams", {})
    state = {name: v for name, v in (state | changes).items() if v is not None}
    torch.save(state, path)
    return path


@pytest.mark.parametrize("schedule", ["cosine", "plateau"])
def test_a_checkpoint_gives_back_all_that_was_saved(tmp_path: Path, file, schedule: str) -> None:
    model, optim = tiny_model(axial_dropout=0.0), OptimConfig(schedule=schedule)
    optimizer = build_optimizer(model, optim, CPU)
    scheduler = build_scheduler(optimizer, optim, 5)
    for param in model.parameters():
        param.grad = torch.randn_like(param)
    optimizer.step()
    scheduler.step(0.7)
    data = TrainingData(file.fingerprint, CHAIN, split_of(file, [1] * 6 + [2] * 6))
    live = {name: value + 1 for name, value in model.state_dict().items()}
    path = tmp_path / "best.pt"
    save_checkpoint(
        path,
        model=torch.compile(model),
        optimizer=optimizer,
        scheduler=scheduler,
        epoch=9,
        metrics={"f1/macro": 0.4, "auroc/macro": float("nan")},
        thresholds=np.linspace(0, 1, 6),
        data=data,
        live_model_state=live,
    )
    loaded = Checkpoint.load(path)
    assert loaded.state["class_names"] == file.class_names
    assert loaded.epoch == 9 and loaded.thresholds.tolist() == np.linspace(0, 1, 6).tolist()
    assert loaded.metric("f1/macro") == 0.4 and loaded.metric("auroc/macro") == -1.0
    assert loaded.data == data
    rebuilt = loaded.build_model()
    assert rebuilt.hparams == model.hparams
    for name, value in model.state_dict().items():
        assert torch.equal(rebuilt.state_dict()[name], value), name
        assert torch.equal(loaded.state["live_model_state"][name], live[name]), name
    again = build_optimizer(rebuilt, optim, CPU)
    again.load_state_dict(loaded.state["optimizer_state"])
    for before, after in zip(model.parameters(), rebuilt.parameters(), strict=True):
        for name, value in optimizer.state[before].items():
            assert torch.equal(again.state[after][name], value), name
    assert loaded.state["scheduler_state"] == scheduler.state_dict()


@pytest.mark.gpu
def test_a_model_on_the_gpu_is_saved_with_cpu_tensors(tmp_path: Path, file, monkeypatch) -> None:
    model = tiny_model().cuda()
    monkeypatch.setattr("tests.fixtures.training.tiny_model", lambda *_args: model)
    state = torch.load(write_checkpoint(tmp_path / "best.pt", file), weights_only=True)
    assert {value.device for value in state["model_state"].values()} == {CPU}


def test_a_failed_save_keeps_the_previous_checkpoint(tmp_path: Path, file, monkeypatch) -> None:
    path = write_checkpoint(tmp_path / "best.pt", file, epoch=1)

    def fail(_state, staged: Path) -> None:
        staged.write_bytes(b"part")
        raise OSError("disk full")

    monkeypatch.setattr(torch, "save", fail)
    with pytest.raises(OSError, match="disk full"):
        write_checkpoint(path, file, epoch=2)
    assert Checkpoint.load(path).epoch == 1 and list(tmp_path.iterdir()) == [path]


def test_options_of_earlier_models_load_when_this_model_has_them(tmp_path: Path, file) -> None:
    """The published checkpoints have these options."""
    path = write_checkpoint(tmp_path / "a.pt", file)
    options = {
        "beat_encoder": "graph_gps",
        "node_rpeak_time": True,
        "node_geom_features": True,
        "phase1_readout": "regional_v2",
        "global_rhythm_features": True,
        "beat_timing": True,
        "phase2": "axial",
        "pooling": "class_queries",
        "cross_lead_mode": "none",
        "gatv2_heads": 4,
    }
    _change(path, model_hparams=options, symmetrize_edges=False)
    assert Checkpoint.load(path).build_model().hparams == tiny_model().hparams


@pytest.mark.parametrize(
    "changes",
    [
        {"model_hparams": {"phase2": "gatv2"}},
        {"model_hparams": {"pooling": "attn"}},
        {"model_hparams": {"beat_encoder": "gine"}},
        {"model_hparams": {"phase1_readout": "mean"}},
        {"model_hparams": {"global_rhythm_features": False}},
        {"model_hparams": {"cross_lead_mode": "lds"}},
        {"symmetrize_edges": True},
    ],
)
def test_checkpoints_of_other_models_are_refused(tmp_path: Path, file, changes) -> None:
    path = _change(write_checkpoint(tmp_path / "a.pt", file), **changes)
    with pytest.raises(ValueError, match="use the branch archive/lynx-v1 or archive/lynx-v2"):
        Checkpoint.load(path)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"dataset_fingerprint": None}, "not a LYNX-ECG checkpoint"),
        ({"thresholds": torch.tensor([0.5])}, "one threshold from 0 to 1 per class"),
        ({"thresholds": torch.tensor([0.5] * 5 + [float("nan")])}, "one threshold from 0 to 1"),
        ({"thresholds": torch.tensor([0.5] * 5 + [1.1])}, "one threshold from 0 to 1"),
        ({"subgraph_representation": {"adjacency": "knn"}}, "adjacency"),
    ],
)
def test_malformed_checkpoints_are_refused(tmp_path: Path, file, changes, message: str) -> None:
    path = _change(write_checkpoint(tmp_path / "a.pt", file), **changes)
    with pytest.raises(ValueError, match=message):
        Checkpoint.load(path)


def test_a_run_resumes_only_with_the_same_data_and_model(tmp_path: Path, file) -> None:
    split = split_of(file, [1] * 6 + [2] * 6)
    saved = Checkpoint.load(write_checkpoint(tmp_path / "a.pt", file, split=split))
    data, model = TrainingData(file.fingerprint, DUAL, split), tiny_model()
    saved.require_same_run(data, model)
    for changed_data, changed_model, name in (
        (replace(data, split=split_of(file, [1] * 7 + [2] * 5)), model, "split"),
        (replace(data, representation=CHAIN), model, "representation"),
        (replace(data, fingerprint=file.fingerprint | {"num_leads": 3}), model, "fingerprint"),
        (data, tiny_model(rhythm="learned"), "model.rhythm"),
    ):
        with pytest.raises(ValueError, match=rf"these differ: \['{name}'\]"):
            saved.require_same_run(changed_data, changed_model)


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"epochs": 1}, "--epochs must be higher"),
        ({"ema_decay": 0.9}, "pass --resume-from-ema"),
        ({"lr": 1e-3}, "'lr': 0.001"),
        ({"weight_decay": 0.5}, "'weight_decay': 0.5"),
        ({"schedule": "plateau"}, "'schedule': 'plateau'"),
    ],
)
def test_a_run_resumes_only_with_the_same_optimization(tmp_path, file, options, message) -> None:
    saved = Checkpoint.load(write_checkpoint(tmp_path / "a.pt", file))
    saved.state["scheduler_state"]["last_epoch"] = 5
    require_resumable(saved, OptimConfig(epochs=4), 5, from_ema=False)
    with pytest.raises(ValueError, match=message):
        require_resumable(saved, OptimConfig(**({"epochs": 4} | options)), 5, from_ema=False)
    with pytest.raises(ValueError, match="'steps': 6"):
        require_resumable(saved, OptimConfig(epochs=4), 6, from_ema=False)
