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
from tests.fixtures.synthetic_graph_hdf5 import (
    make_beat_graph,
    make_exam_metadata,
    tiny_dataset_config,
    write_exams,
)
from training.checkpoint import (
    load_checkpoint,
    reconstruct_model_from_ckpt,
    resolve_split_record,
)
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
    exams = []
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
        exams.append((metadata, graphs))
    return write_exams(out, tiny_dataset_config(), exams)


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
            "axial_layers": 1,
            "axial_lead_layers": 1,
            "axial_heads": 2,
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
    from cli.train import main

    h5_path = _build_cli_h5(tmp_path)
    meta = read_hdf5_meta(h5_path)
    preset_path = _write_preset(tmp_path, h5_path)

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


def test_split_normal_checkpoint_scores_only_its_test_part(tmp_path: Path) -> None:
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


def test_cli_train_resume_extends_cosine_schedule_and_rejects_mismatches(tmp_path: Path) -> None:
    from cli.train import main as train_main

    h5_path = _build_cli_h5(tmp_path)
    preset_path = _write_preset(
        tmp_path,
        h5_path,
        epochs=2,
        schedule="cosine",
        warmup_epochs=0.5,
        ema_decay=0.99,
    )
    assert train_main(["--config", str(preset_path), "--device", "cpu"]) == 0

    run_dir = tmp_path / "results" / "cli_smoke_split_paper_s42"
    ckpt_ep = run_dir / "best_f1_val.pt"
    assert ckpt_ep.exists()
    orig_state = load_checkpoint(ckpt_ep)
    orig_epoch = int(orig_state["epoch"])
    assert 1 <= orig_epoch <= 2
    assert "live_model_state" in orig_state
    assert any(
        not torch.equal(orig_state["live_model_state"][k], orig_state["model_state"][k])
        for k in orig_state["live_model_state"]
    )

    with pytest.raises(ValueError, match="already at epoch"):
        train_main(
            [
                "--config",
                str(preset_path),
                "--device",
                "cpu",
                "--epochs",
                str(orig_epoch),
                "--resume",
                str(ckpt_ep),
            ]
        )

    bad_rep = tmp_path / "bad_rep.json"
    bad_payload = json.loads(preset_path.read_text())
    bad_payload["subgraph_representation"]["adjacency"] = "stored_visibility"
    bad_payload["optim"]["epochs"] = 4
    bad_rep.write_text(json.dumps(bad_payload))
    with pytest.raises(ValueError, match="subgraph_representation"):
        train_main(["--config", str(bad_rep), "--device", "cpu", "--resume", str(ckpt_ep)])

    no_split_ckpt = tmp_path / "no_split.pt"
    no_split_state = {k: v for k, v in orig_state.items() if k != "split"}
    torch.save(no_split_state, no_split_ckpt)
    with pytest.raises(ValueError, match="no 'split' record"):
        train_main(
            [
                "--config",
                str(preset_path),
                "--device",
                "cpu",
                "--epochs",
                "4",
                "--resume",
                str(no_split_ckpt),
            ]
        )

    bad_bs = tmp_path / "bad_bs.json"
    bad_bs_payload = json.loads(preset_path.read_text())
    bad_bs_payload["optim"]["batch_size"] = 4
    bad_bs_payload["optim"]["epochs"] = 4
    bad_bs.write_text(json.dumps(bad_bs_payload))
    with pytest.raises(ValueError, match="cosine step count"):
        train_main(["--config", str(bad_bs), "--device", "cpu", "--resume", str(ckpt_ep)])

    bad_drop = tmp_path / "bad_drop.json"
    bad_drop_payload = json.loads(preset_path.read_text())
    bad_drop_payload["model"]["dropout"] = 0.25
    bad_drop_payload["optim"]["epochs"] = 4
    bad_drop.write_text(json.dumps(bad_drop_payload))
    with pytest.raises(ValueError, match="model_hparams"):
        train_main(["--config", str(bad_drop), "--device", "cpu", "--resume", str(ckpt_ep)])

    bad_lr = tmp_path / "bad_lr.json"
    bad_lr_payload = json.loads(preset_path.read_text())
    bad_lr_payload["optim"]["lr"] = 5e-3
    bad_lr_payload["optim"]["epochs"] = 4
    bad_lr.write_text(json.dumps(bad_lr_payload))
    with pytest.raises(ValueError, match="base_lr"):
        train_main(["--config", str(bad_lr), "--device", "cpu", "--resume", str(ckpt_ep)])

    legacy_ema_ckpt = tmp_path / "legacy_ema.pt"
    legacy_ema_state = {k: v for k, v in orig_state.items() if k != "live_model_state"}
    torch.save(legacy_ema_state, legacy_ema_ckpt)
    with pytest.raises(ValueError, match="--resume-from-ema"):
        train_main(
            [
                "--config",
                str(preset_path),
                "--device",
                "cpu",
                "--epochs",
                "4",
                "--resume",
                str(legacy_ema_ckpt),
            ]
        )

    warm_results = tmp_path / "warm_results"
    assert (
        train_main(
            [
                "--config",
                str(preset_path),
                "--device",
                "cpu",
                "--results-dir",
                str(warm_results),
                "--epochs",
                "4",
                "--resume",
                str(legacy_ema_ckpt),
                "--resume-from-ema",
            ]
        )
        == 0
    )
    warm_summary = json.loads(
        (warm_results / "cli_smoke_split_paper_s42" / "run_summary.json").read_text()
    )
    assert warm_summary["resumed_from_ema_warm"] is True

    future_results = tmp_path / "future_results"
    future_dir = future_results / "cli_smoke_split_paper_s42"
    future_dir.mkdir(parents=True)
    future_state = dict(orig_state)
    future_state["epoch"] = orig_epoch + 1
    torch.save(future_state, future_dir / "best_f1_val.pt")
    with pytest.raises(ValueError, match="future epoch"):
        train_main(
            [
                "--config",
                str(preset_path),
                "--device",
                "cpu",
                "--results-dir",
                str(future_results),
                "--epochs",
                "4",
                "--resume",
                str(ckpt_ep),
            ]
        )
    assert not (future_dir / "preset.json").exists()

    resumed_results = tmp_path / "resumed_results"
    assert (
        train_main(
            [
                "--config",
                str(preset_path),
                "--device",
                "cpu",
                "--results-dir",
                str(resumed_results),
                "--epochs",
                "4",
                "--resume",
                str(ckpt_ep),
            ]
        )
        == 0
    )

    resumed_dir = resumed_results / "cli_smoke_split_paper_s42"
    summary = json.loads((resumed_dir / "run_summary.json").read_text())
    assert summary["resumed_from"] == str(ckpt_ep)
    assert summary["resumed_epoch"] == orig_epoch
    history = json.loads((resumed_dir / "history.json").read_text())
    assert [int(row["epoch"]) for row in history] == list(range(orig_epoch + 1, 5))
    assert (resumed_dir / "best_f1_val.pt").exists()
    assert (resumed_dir / "best_pr_auc_val.pt").exists()
    assert math.isclose(history[-1]["lr"], 0.0, abs_tol=1e-9)


def test_cli_train_plateau_checkpoint_saves_post_eval_scheduler_state(tmp_path: Path) -> None:
    from cli.train import main as train_main

    h5_path = _build_cli_h5(tmp_path)
    preset_path = _write_preset(
        tmp_path,
        h5_path,
        epochs=1,
        schedule="plateau",
        scheduler_patience=0,
        scheduler_factor=0.5,
    )
    assert train_main(["--config", str(preset_path), "--device", "cpu"]) == 0
    ckpt = tmp_path / "results" / "cli_smoke_split_paper_s42" / "best_f1_val.pt"
    state = load_checkpoint(ckpt)
    assert state["scheduler_state"]["last_epoch"] == 1
    assert state["scheduler_state"]["best"] >= 0.0
