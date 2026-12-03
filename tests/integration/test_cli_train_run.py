from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from write_patient_hash_split import patient_hash_val_mask

from config.train_models import SubgraphRepresentationConfig
from dataset.hdf5_writer import DatasetWriter
from tests.fixtures.synthetic_graph_hdf5 import (
    make_beat_graph,
    make_exam_metadata,
    tiny_dataset_config,
)
from training.checkpoint import load_checkpoint, reconstruct_model_from_ckpt, resolve_split_record
from training.hdf5_meta import DatasetFingerprint, read_hdf5_meta
from training.inference import load_checkpoint_and_dataset
from training.splits import PART_TEST, draw_normal_split, write_split_file

pytestmark = pytest.mark.integration

CLASS_NAMES = ("NORM", "MI")
_LABEL_TAXONOMY = "synthetic_binary_v1"
_TRAIN_LAYOUT = [
    ("E000", 0),
    ("E001", 1),
    ("E002", 0),
    ("E003", 1),
    ("E004", 0),
    ("E005", 1),
    ("E006", 0),
    ("E007", 1),
    ("E008", 0),
    ("E009", 1),
]
_TEST_LAYOUT = [
    ("T000", 0),
    ("T001", 1),
]
_EXPECTED_REPRESENTATION = SubgraphRepresentationConfig(
    adjacency="temporal_chain",
    edge_attributes="zero",
).model_dump()


def _write_cli_h5(out: Path, layout: list[tuple[str, int]]) -> Path:
    writer = DatasetWriter(
        out,
        config=tiny_dataset_config(),
        label_taxonomy=_LABEL_TAXONOMY,
        label_names=CLASS_NAMES,
        created_by_version="test",
    )
    for exam_id, positive_class in layout:
        graphs = [
            make_beat_graph(exam_id=exam_id, lead=lead, beat_index=beat)
            for lead in (0, 1)
            for beat in (0, 1, 2)
        ]
        metadata = make_exam_metadata(
            exam_id,
            positive_class,
            -1,
            label_names=CLASS_NAMES,
            label_taxonomy=_LABEL_TAXONOMY,
        )
        writer.add_exam(metadata, graphs)
    writer.finalize()
    return out


def _build_cli_h5(tmp_path: Path) -> Path:
    return _write_cli_h5(tmp_path / "cli_train.h5", _TRAIN_LAYOUT)


def _build_cli_test_h5(tmp_path: Path) -> Path:
    return _write_cli_h5(tmp_path / "cli_test.h5", _TEST_LAYOUT)


def _write_split(tmp_path: Path, h5_path: Path) -> Path:
    meta = read_hdf5_meta(h5_path)
    assert meta.patient_ids is not None
    val = patient_hash_val_mask(meta.patient_ids.astype(str), val_fraction=0.2, seed=3)
    path = tmp_path / "split.csv"
    write_split_file(path, train_ids=meta.exam_ids[~val], val_ids=meta.exam_ids[val])
    return path


def _preset_dict(
    h5_path: Path,
    test_h5_path: Path,
    split_path: Path,
    results_dir: Path,
    *,
    run_name: str = "cli_smoke",
    **optim_overrides,
) -> dict:
    optim = {
        "epochs": 1,
        "batch_size": 2,
        "lr": 1e-3,
        "eval_val_every_epochs": 1,
        "log_every_steps": 1000,
        "early_stop_patience": 10,
        "num_workers": 0,
        "compile": False,
        "seed": 42,
    }
    optim.update(optim_overrides)
    return {
        "run_name": run_name,
        "dataset_path": str(h5_path),
        "test_dataset_path": str(test_h5_path),
        "split": "split_paper",
        "split_paths": {"split_paper": str(split_path)},
        "results_dir": str(results_dir),
        "subgraph_representation": {
            "adjacency": "temporal_chain",
            "edge_attributes": "zero",
        },
        "model": {
            "hidden_channels": 16,
            "in_channels": 2,
            "edge_dim": 2,
            "beat_encoder": {
                "method": "gine",
                "layers": 1,
                "gine": {"mlp_hidden": 16},
            },
            "dropout": 0.1,
            "gatv2_heads": 2,
            "gatv2_layers": 1,
            "gatv2_max_edge_step": 1,
            "gatv2_edge_step_mode": "signed",
            "head_hidden_multiplier": 0.5,
            "head_dropout": 0.04,
        },
        "optim": optim,
        "ddp": {"launcher": "single", "gpus": 1},
    }


def _write_preset(tmp_path: Path, h5_path: Path, **kwargs) -> Path:
    path = tmp_path / "preset.json"
    test_h5_path = _build_cli_test_h5(tmp_path)
    path.write_text(
        json.dumps(
            _preset_dict(
                h5_path,
                test_h5_path,
                _write_split(tmp_path, h5_path),
                tmp_path / "results",
                **kwargs,
            )
        )
    )
    return path


def _assert_checkpoint_contract(path: Path, expected_fingerprint) -> None:
    reconstructed, state = reconstruct_model_from_ckpt(path)
    assert reconstructed.hparams["num_classes"] == len(CLASS_NAMES)
    assert reconstructed.hparams["num_leads"] == 2
    assert state["subgraph_representation"] == _EXPECTED_REPRESENTATION
    assert DatasetFingerprint(**state["dataset_fingerprint"]) == expected_fingerprint
    assert list(state["class_names"]) == list(CLASS_NAMES)
    assert state["symmetrize_edges"] is False
    thresholds = np.asarray(state["thresholds"], dtype=np.float64)
    assert thresholds.shape == (2,)
    assert np.all(np.isfinite(thresholds))
    assert np.all((thresholds >= 0.0) & (thresholds <= 1.0))


def test_cli_train_run_succeeds(tmp_path: Path) -> None:
    """One CLI run with the passive EMA stream on checks both weight streams.
    The EMA-off case is covered by test_train_without_ema_has_no_ema_artifacts."""
    from cli.train import main

    h5_path = _build_cli_h5(tmp_path)
    meta = read_hdf5_meta(h5_path)
    preset_path = _write_preset(tmp_path, h5_path, ema_decay=0.9)

    assert main(["--config", str(preset_path), "--device", "cpu"]) == 0

    run_dir = tmp_path / "results" / "cli_smoke_split_paper_s42"
    summary = json.loads((run_dir / "run_summary.json").read_text())
    assert summary["subgraph_representation"] == {
        **_EXPECTED_REPRESENTATION,
        "symmetrize_edges": False,
    }
    assert summary["classes"]["names"] == list(CLASS_NAMES)
    assert summary["splits"]["train"]["exams"] == 8
    assert summary["splits"]["val"]["exams"] == 2
    assert summary["splits"]["test"]["exams"] == 2
    assert summary["prevalence"]["NORM"]["test"]["count"] == 1
    assert summary["prevalence"]["MI"]["test"]["count"] == 1

    snapshot = json.loads((run_dir / "preset.json").read_text())
    assert snapshot["run_name"] == "cli_smoke"
    assert snapshot["subgraph_representation"] == _EXPECTED_REPRESENTATION

    history = json.loads((run_dir / "history.json").read_text())
    assert isinstance(history, list) and history
    assert all(isinstance(row, dict) for row in history)
    assert all("val_ema/f1/macro" in row for row in history)

    best_f1 = run_dir / "best_f1_val.pt"
    assert best_f1.exists()
    assert (run_dir / "best_pr_auc_val.pt").exists()

    test_report = json.loads((run_dir / "test_metrics.json").read_text())
    assert test_report["threshold_source"] == "ckpt"
    _, best_state = reconstruct_model_from_ckpt(run_dir / "best_f1_val.pt")
    assert test_report["threshold"] == np.asarray(best_state["thresholds"]).tolist()
    val_thresholds = [row for row in history if "val/threshold/NORM" in row]
    assert val_thresholds
    metrics = test_report["metrics"]
    for key in ("f1/macro", "pr_auc/macro", "auroc/macro"):
        assert math.isfinite(metrics[key])
        assert 0.0 <= metrics[key] <= 1.0
    assert math.isfinite(metrics["brier/macro"])
    assert metrics["brier/macro"] >= 0.0
    assert math.isfinite(metrics["ece/macro"])
    assert metrics["confusion/NORM/tp"] >= 0.0

    _assert_checkpoint_contract(best_f1, meta.fingerprint)
    _assert_checkpoint_contract(run_dir / "best_f1_val_ema.pt", meta.fingerprint)
    ema_report = json.loads((run_dir / "test_metrics_ema.json").read_text())
    assert 0.0 <= ema_report["metrics"]["f1/macro"] <= 1.0


def test_cli_train_run_missing_checkpoint_returns_1(tmp_path: Path, monkeypatch, capsys) -> None:
    from cli.train import main

    h5_path = _build_cli_h5(tmp_path)
    preset_path = _write_preset(tmp_path, h5_path)

    monkeypatch.setattr("cli.train.train", lambda **_kwargs: SimpleNamespace(history=[]))

    assert main(["--config", str(preset_path), "--device", "cpu"]) == 1
    run_dir = tmp_path / "results" / "cli_smoke_split_paper_s42"
    assert not (run_dir / "best_f1_val.pt").exists()
    assert not (run_dir / "test_metrics.json").exists()
    assert (run_dir / "history.json").exists()
    stderr = capsys.readouterr().err
    assert "not produced" in stderr
    assert "skipping final test evaluation" in stderr


def test_cli_train_seed_fixes_the_initial_weights(tmp_path: Path) -> None:
    from cli.train import main

    h5_path = _build_cli_h5(tmp_path)
    weights = []
    for run, outside_seed in (("a", 0), ("b", 1)):
        run_dir = tmp_path / run
        run_dir.mkdir()
        preset_path = _write_preset(run_dir, h5_path)
        torch.manual_seed(outside_seed)
        assert main(["--config", str(preset_path), "--device", "cpu"]) == 0
        ckpt = run_dir / "results" / "cli_smoke_split_paper_s42" / "best_pr_auc_val.pt"
        weights.append(torch.load(ckpt, map_location="cpu", weights_only=False)["model_state"])
    assert weights[0].keys() == weights[1].keys()
    assert all(torch.equal(weights[0][key], weights[1][key]) for key in weights[0])


def test_cli_train_seed_flag_writes_one_run_directory_per_seed(tmp_path: Path, monkeypatch) -> None:
    from cli.train import main

    h5_path = _build_cli_h5(tmp_path)
    preset_path = _write_preset(tmp_path, h5_path)
    monkeypatch.setattr("cli.train.train", lambda **_kwargs: SimpleNamespace(history=[]))

    for seed in (7, 8):
        assert main(["--config", str(preset_path), "--device", "cpu", "--seed", str(seed)]) == 1

    for seed in (7, 8):
        snapshot = json.loads(
            (tmp_path / "results" / f"cli_smoke_split_paper_s{seed}" / "preset.json").read_text()
        )
        assert snapshot["optim"]["seed"] == seed
    assert not (tmp_path / "results" / "cli_smoke_split_paper_s42").exists()


def test_split_normal_checkpoint_scores_only_its_test_part(tmp_path: Path) -> None:
    """A split_normal checkpoint scores its held-out exams and refuses the training file."""
    from cli.evaluate import main as evaluate_main
    from cli.train import main as train_main

    layout = [(f"E{i:03d}", i % 2) for i in range(40)]
    h5_path = _write_cli_h5(tmp_path / "cli_normal.h5", layout)
    preset_path = _write_preset(tmp_path, h5_path)
    train_args = ["--config", str(preset_path), "--device", "cpu", "--split", "split_normal"]
    assert train_main(train_args) == 0

    run_dir = tmp_path / "results" / "cli_smoke_split_normal_s42"
    summary = json.loads((run_dir / "run_summary.json").read_text())
    _, _, expected_test = draw_normal_split(len(layout), 42)
    assert summary["split"]["name"] == "split_normal"
    assert summary["split"]["test_part"]["exams"] == expected_test.size == 4

    ckpt = run_dir / "best_f1_val.pt"
    common = ["--ckpt", str(ckpt), "--dataset", str(h5_path), "--device", "cpu"]
    common += ["--num-workers", "0"]
    out = tmp_path / "test_part.json"
    assert evaluate_main([*common, "--test-part", "--output", str(out)]) == 0
    report = json.loads(out.read_text())
    assert report["split"] == "split_normal"
    assert report["test_part"] is True
    assert report["num_exams"] == expected_test.size

    with load_checkpoint_and_dataset(ckpt, h5_path, torch.device("cpu"), test_part=True) as bundle:
        scored = bundle.dataset.exam_indices
    record = resolve_split_record(load_checkpoint(ckpt))
    assert record is not None
    assert scored.tolist() == expected_test.tolist()
    assert record.part[scored].tolist() == [PART_TEST] * expected_test.size

    with pytest.raises(ValueError, match="train or val exams of split_normal"):
        evaluate_main(common)
