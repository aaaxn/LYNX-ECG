"""``train`` from the command line on tiny exams: results, resuming, and two processes."""

from __future__ import annotations

import itertools
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pytest
import torch
from torch.nn.functional import binary_cross_entropy_with_logits

from lynx_ecg.cli.train import _parse_args, main
from lynx_ecg.config.training import OptimConfig, TrainPreset, load_train_preset
from lynx_ecg.training.checkpoint import Checkpoint
from lynx_ecg.training.graph_file import GraphFile
from lynx_ecg.training.loop import build_optimizer, build_scheduler, training_step
from tests.fixtures.training import CPU, DUAL, tiny_model, whole_dataset, write_graph_file

pytestmark = pytest.mark.integration

TINY_MODEL = {
    "hidden_channels": 16,
    "beat_encoder": {"layers": 1, "mlp_hidden": 32, "heads": 2},
    "axial_layers": 1,
    "axial_heads": 2,
}


def write_preset(
    folder: Path, file: GraphFile, *, split: str = "split_patient_free", **changes: Any
) -> tuple[Path, TrainPreset]:
    """The first 70% of the exams of the file are train, then 15% val and 15% test."""
    n = file.num_exams
    parts = np.repeat(["train", "val", "test"], [n * 7 // 10, n * 3 // 20, n])[:n]
    rows = [f"{exam_id},{part}" for exam_id, part in zip(file.exam_ids, parts, strict=True)]
    (folder / "split.csv").write_text("\n".join(["exam_id,split", *rows]) + "\n")
    values = {
        "run_name": "tiny",
        "dataset_path": str(file.path),
        "test_dataset_path": None,
        "split": split,
        "split_paths": {"split_patient_free": str(folder / "split.csv")},
        "results_dir": str(folder / "results"),
        "model": TINY_MODEL | changes.pop("model", {}),
        "optim": {"epochs": 2, "batch_size": 8, "num_workers": 0} | changes.pop("optim", {}),
        **changes,
    }
    path = folder / "preset.json"
    path.write_text(json.dumps(values))
    return path, load_train_preset(path)


def _train(preset: Path, *args: str) -> Path:
    """Run ``train`` on the CPU and return the folder of the run."""
    assert main(["--config", str(preset), "--device", "cpu", *args]) == 0
    results = Path(args[args.index("--results-dir") + 1]) if "--results-dir" in args else None
    (run_dir,) = (results or preset.parent / "results").iterdir()
    return run_dir


def _history(run_dir: Path) -> list[dict[str, float]]:
    return json.loads((run_dir / "history.json").read_text())


@pytest.fixture(scope="module")
def file(tmp_path_factory) -> GraphFile:
    """Of 40 exams, 20 are positive for A, 10 for B, and 10 are negative."""
    path = tmp_path_factory.mktemp("train") / "train.h5"
    write_graph_file(path, n_exams=40, label_names=("A", "B"))
    with h5py.File(path, "r+") as h5:
        labels = h5["exam_labels"][:]
        labels[3::4] = 0
        h5["exam_labels"][:] = labels
    return GraphFile.read(path)


def test_train_writes_the_summary_the_best_checkpoints_and_the_test_score(tmp_path, file) -> None:
    test_file = write_graph_file(tmp_path / "test.h5", n_exams=6, label_names=("A", "B"))
    path, preset = write_preset(
        tmp_path,
        file,
        test_dataset_path=str(test_file.path),
        sampling={"mode": "dynamic_pos_neg", "n_neg": 3, "cyclic_ipw": True},
    )
    run_dir = _train(path)
    assert run_dir.name == "tiny_split_patient_free_s0"
    summary = json.loads((run_dir / "run_summary.json").read_text())
    train = np.arange(28)
    assert summary["splits"] == {
        "train": {"exams": 28, "graphs": 168, "subgraph_edges": file.visible_edges[train].sum()},
        "val": {"exams": 6, "graphs": 36, "subgraph_edges": file.visible_edges[28:34].sum()},
        "test": {"exams": 6, "graphs": 36, "subgraph_edges": test_file.visible_edges.sum()},
    }
    assert summary["prevalence"]["A"]["train"] == {"count": 14, "pct": 50.0}
    assert summary["split"]["test_part"] == {"exams": 6, "positives": {"A": 3, "B": 1}}
    assert summary["sampling"] == {
        "mode": "dynamic_pos_neg",
        "cyclic_ipw": True,
        "pool": {"n_pos": 21, "n_neg": 7},
        "per_epoch": {"exams": 24, "n_pos": 21, "n_neg": 3},
    }
    assert TrainPreset.model_validate_json((run_dir / "preset.json").read_text()) == preset

    history = _history(run_dir)
    assert [row["epoch"] for row in history] == [1, 2] and history[-1]["lr"] == 0.0
    best = Checkpoint.load(run_dir / "best_f1_val.pt")
    assert best.metric("f1/macro") == max(row["val/f1/macro"] for row in history)
    area = Checkpoint.load(run_dir / "best_pr_auc_val.pt").metric("pr_auc/macro")
    assert area == max(row["val/pr_auc/macro"] for row in history)
    scored = json.loads((run_dir / "test_metrics.json").read_text())
    assert scored["threshold"] == best.thresholds.tolist() and scored["threshold_source"] == "ckpt"
    assert 0 <= scored["metrics"]["f1/macro"] <= 1


def test_a_resumed_run_ends_like_an_uninterrupted_one(tmp_path: Path, file) -> None:
    """With an average of the weights, whose state must also come back."""
    optim = {"epochs": 3, "schedule": "plateau", "ema_decay": 0.9}
    path, _ = write_preset(tmp_path, file, model={"dropout": 0.0, "head_dropout": 0.0}, optim=optim)
    whole = _train(path)
    first = _train(path, "--epochs", "1", "--results-dir", str(tmp_path / "first"))
    checkpoint = first / "best_f1_val.pt"
    resumed = _train(path, "--resume", str(checkpoint), "--results-dir", str(tmp_path / "resumed"))
    assert [row["epoch"] for row in _history(resumed)] == [2, 3]
    for ours, expected in zip(_history(resumed), _history(whole)[1:], strict=True):
        for name in expected.keys() - {"epoch_time_s", "patience_left"}:
            assert ours[name] == pytest.approx(expected[name], abs=1e-6, nan_ok=True), name

    state = torch.load(checkpoint, weights_only=True)
    del state["live_model_state"]
    torch.save(state, tmp_path / "averaged_only.pt")
    warm = ["--resume", str(tmp_path / "averaged_only.pt")]
    with pytest.raises(ValueError, match="--resume-from-ema"):
        _train(path, *warm)
    warm_dir = _train(path, *warm, "--resume-from-ema", "--results-dir", str(tmp_path / "warm"))
    assert json.loads((warm_dir / "run_summary.json").read_text())["resumed_from_ema_warm"]
    with pytest.raises(ValueError, match="after"):
        _train(path, "--resume", str(checkpoint))


def test_two_processes_train_like_one(tmp_path: Path, file) -> None:
    """Two processes with batches of 4 take the same steps as one with batches of 8."""
    no_dropout = {"dropout": 0.0, "head_dropout": 0.0}
    path, _ = write_preset(tmp_path, file, model=no_dropout, optim={"batch_size": 8, "epochs": 2})
    single = _train(path)
    path, _ = write_preset(
        tmp_path, file, model=no_dropout, optim={"batch_size": 4, "epochs": 2}, run_name="pair"
    )
    results = tmp_path / "pair_results"
    command = [sys.executable, "-m", "lynx_ecg.cli.train", "--config", str(path)]
    command += ["--results-dir", str(results), "--device", "cpu", "--launcher", "ddp"]
    env = os.environ | {"PATH": f"{Path(sys.executable).parent}:{os.environ['PATH']}"}
    env |= {"CUDA_VISIBLE_DEVICES": "", "PYTHONPATH": "src"}
    subprocess.run([*command, "--gpus", "2"], env=env, check=True, timeout=300)
    (pair,) = results.iterdir()
    for ours, expected in zip(_history(pair), _history(single), strict=True):
        for name in expected.keys() - {"epoch_time_s"}:
            assert ours[name] == pytest.approx(expected[name], abs=1e-5, nan_ok=True), name
    # Compare the outputs, because AdamW moves by rounding errors the weights that a softmax cancels.
    inputs = whole_dataset(file).__getitems__(range(40)).model_inputs(CPU)
    with torch.no_grad():
        logits = [
            Checkpoint.load(run / "best_f1_val.pt").build_model().eval()(**inputs).logits
            for run in (pair, single)
        ]
    torch.testing.assert_close(*logits, rtol=0, atol=1e-5)


@pytest.mark.parametrize("sizes", [[4, 4], [2, 3, 1]])
def test_accumulated_steps_equal_one_large_batch(file: GraphFile, sizes: list[int]) -> None:
    dataset = whole_dataset(file)
    ends = np.cumsum(sizes)
    windows = [
        [
            dataset.__getitems__(range(end - size, end))
            for end, size in zip(ends, sizes, strict=True)
        ],
        [dataset.__getitems__(range(sum(sizes)))],
    ]
    weights, losses = [], []
    for window in windows:
        model = tiny_model(num_classes=2, dropout=0.0, head_dropout=0.0)
        optimizer = build_optimizer(model, OptimConfig(), CPU)
        loss, count = training_step(
            model, optimizer, window, CPU, binary_cross_entropy_with_logits, grad_clip_norm=0.01
        )
        gradients = torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None])
        assert gradients.norm() == pytest.approx(0.01, rel=1e-3) and count == sum(sizes)
        weights.append(gradients)
        losses.append(float(loss))
    torch.testing.assert_close(*weights, rtol=1e-4, atol=1e-7)
    assert losses[0] == pytest.approx(losses[1], rel=1e-5)


def test_the_cosine_schedule_warms_up_and_reaches_zero() -> None:
    optim = OptimConfig(epochs=4, warmup_epochs=1.0, lr=0.1)
    optimizer = build_optimizer(tiny_model(), optim, CPU)
    scheduler = build_scheduler(optimizer, optim, 5)
    rates = []
    for _ in range(21):
        rates.append(optimizer.param_groups[0]["lr"])
        optimizer.step()
        scheduler.step()
    assert rates[:6] == pytest.approx([0.02, 0.04, 0.06, 0.08, 0.1, 0.1])
    assert rates[12] > 0.05 > rates[13] and rates[20] == 0
    assert all(later < earlier for earlier, later in itertools.pairwise(rates[5:]))


def test_arguments_replace_values_of_the_preset(tmp_path: Path, file, monkeypatch) -> None:
    path, preset = write_preset(tmp_path, file)
    given = ["--dataset-path", "/d.h5", "--split", "split_normal", "--seed", "7", "--gpus", "2"]
    args = _parse_args(["--config", str(path), *given])
    changed = load_train_preset(path, args.overrides).model_dump()
    expected = preset.model_dump() | {"dataset_path": "/d.h5", "split": "split_normal"}
    expected["optim"] |= {"seed": 7}
    expected["ddp"] |= {"gpus": 2}
    assert changed == expected and changed["subgraph_representation"] == DUAL.model_dump()

    monkeypatch.setenv("WORLD_SIZE", "4")
    with pytest.raises(ValueError, match="torchrun started 4 processes, not 2"):
        main(["--config", str(path), "--launcher", "ddp", "--gpus", "2"])
    monkeypatch.delenv("WORLD_SIZE")
    with pytest.raises(ValueError, match="must name 2 devices"):
        main(["--config", str(path), "--launcher", "ddp", "--gpus", "2", "--ddp-devices", "0,0,1"])
    nested = load_train_preset(path, {"model.beat_encoder.type": "graph"})
    assert nested.model.beat_encoder.type == "graph"
