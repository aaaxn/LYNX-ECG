from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from write_patient_hash_split import patient_hash_val_mask

from config.train_models import SubgraphRepresentationConfig
from tests.fixtures.synthetic_graph_hdf5 import (
    make_compact_exam,
    make_exam_metadata,
    tiny_dataset_config,
    write_exams,
)
from training.checkpoint import load_checkpoint, reconstruct_model_from_ckpt, resolve_split_record
from training.hdf5_meta import DatasetFingerprint, read_hdf5_meta
from training.inference import load_checkpoint_and_dataset
from training.splits import PART_TEST, draw_normal_split, write_split_file

pytestmark = pytest.mark.integration

CLASS_NAMES = ("NORM", "MI")
_TRAIN_LAYOUT = [(f"E{i:03d}", i % 2) for i in range(10)]
_TEST_LAYOUT = [("T000", 0), ("T001", 1)]
_EXPECTED_REP = SubgraphRepresentationConfig(
    adjacency="dual_visibility", edge_attributes="derived"
).model_dump()


def _write_cli_h5(out: Path, layout: list[tuple[str, int]]) -> Path:
    exams = [
        (
            make_exam_metadata(
                eid, cls, -1, label_names=CLASS_NAMES, label_taxonomy="synthetic_v1"
            ),
            make_compact_exam(exam_id=eid, n_leads=2, n_beats=3, n_nodes=8),
        )
        for eid, cls in layout
    ]
    return write_exams(out, tiny_dataset_config(), exams)


def _write_split(tmp_path: Path, h5_path: Path) -> Path:
    meta = read_hdf5_meta(h5_path)
    assert meta.patient_ids is not None
    val = patient_hash_val_mask(meta.patient_ids.astype(str), val_fraction=0.2, seed=3)
    path = tmp_path / "split.csv"
    write_split_file(path, train_ids=meta.exam_ids[~val], val_ids=meta.exam_ids[val])
    return path


def _write_preset(tmp_path: Path, h5_path: Path, **optim_overrides) -> Path:
    test_h5 = _write_cli_h5(tmp_path / "cli_test.h5", _TEST_LAYOUT)
    payload = {
        "run_name": "cli_smoke",
        "dataset_path": str(h5_path),
        "test_dataset_path": str(test_h5),
        "split": "split_paper",
        "split_paths": {"split_paper": str(_write_split(tmp_path, h5_path))},
        "results_dir": str(tmp_path / "results"),
        "subgraph_representation": _EXPECTED_REP,
        "model": {
            "hidden_channels": 16,
            "beat_encoder": {"layers": 1, "mlp_hidden": 16, "heads": 2},
            "axial_layers": 1,
            "axial_lead_layers": 1,
            "axial_heads": 2,
        },
        "optim": {
            "epochs": 1,
            "batch_size": 2,
            "lr": 1e-3,
            "schedule": "plateau",
            "log_every_steps": 1000,
            "num_workers": 0,
            "seed": 42,
            **optim_overrides,
        },
        "ddp": {"launcher": "single", "gpus": 1},
    }
    path = tmp_path / "preset.json"
    path.write_text(json.dumps(payload))
    return path


def test_cli_train_run_succeeds(tmp_path: Path) -> None:
    from cli.train import main

    h5_path = _write_cli_h5(tmp_path / "cli_train.h5", _TRAIN_LAYOUT)
    meta = read_hdf5_meta(h5_path)
    preset_path = _write_preset(tmp_path, h5_path)

    assert main(["--config", str(preset_path), "--device", "cpu"]) == 0
    run_dir = tmp_path / "results" / "cli_smoke_split_paper_s42"
    summary = json.loads((run_dir / "run_summary.json").read_text())
    assert summary["subgraph_representation"] == _EXPECTED_REP
    assert summary["splits"]["train"]["exams"] == 8 and summary["splits"]["val"]["exams"] == 2
    assert (run_dir / "best_f1_val.pt").exists() and (run_dir / "best_pr_auc_val.pt").exists()

    reconstructed, state = reconstruct_model_from_ckpt(run_dir / "best_f1_val.pt")
    assert reconstructed.hparams["num_classes"] == 2
    assert DatasetFingerprint(**state["dataset_fingerprint"]) == meta.fingerprint
    report = json.loads((run_dir / "test_metrics.json").read_text())
    assert report["threshold_source"] == "ckpt"
    assert math.isfinite(report["metrics"]["f1/macro"])


def test_cli_train_run_missing_checkpoint_returns_1(tmp_path: Path, monkeypatch, capsys) -> None:
    from cli.train import main

    h5_path = _write_cli_h5(tmp_path / "cli_train.h5", _TRAIN_LAYOUT)
    preset_path = _write_preset(tmp_path, h5_path)
    monkeypatch.setattr("cli.train.train", lambda **_kwargs: SimpleNamespace(history=[]))
    assert main(["--config", str(preset_path), "--device", "cpu"]) == 1
    assert "skipping final test evaluation" in capsys.readouterr().err


def test_split_normal_checkpoint_scores_only_its_test_part(tmp_path: Path) -> None:
    from cli.evaluate import main as evaluate_main
    from cli.train import main as train_main

    layout = [(f"E{i:03d}", i % 2) for i in range(40)]
    h5_path = _write_cli_h5(tmp_path / "cli_normal.h5", layout)
    preset_path = _write_preset(tmp_path, h5_path)
    assert (
        train_main(["--config", str(preset_path), "--device", "cpu", "--split", "split_normal"])
        == 0
    )

    run_dir = tmp_path / "results" / "cli_smoke_split_normal_s42"
    _, _, expected_test = draw_normal_split(len(layout), 42)
    ckpt = run_dir / "best_f1_val.pt"
    common = [
        "--ckpt",
        str(ckpt),
        "--dataset",
        str(h5_path),
        "--device",
        "cpu",
        "--num-workers",
        "0",
    ]
    out = tmp_path / "test_part.json"
    assert evaluate_main([*common, "--test-part", "--output", str(out)]) == 0
    assert json.loads(out.read_text())["num_exams"] == expected_test.size

    with load_checkpoint_and_dataset(ckpt, h5_path, torch.device("cpu"), test_part=True) as bundle:
        scored = bundle.dataset.exam_indices
    record = resolve_split_record(load_checkpoint(ckpt))
    assert record is not None and scored.tolist() == expected_test.tolist()
    assert record.part[scored].tolist() == [PART_TEST] * expected_test.size
    with pytest.raises(ValueError, match="train or val exams of split_normal"):
        evaluate_main(common)


def test_cli_train_resume_extends_cosine_schedule_and_rejects_mismatches(tmp_path: Path) -> None:
    from cli.train import main as train_main

    h5_path = _write_cli_h5(tmp_path / "cli_train.h5", _TRAIN_LAYOUT)
    preset_path = _write_preset(
        tmp_path, h5_path, epochs=2, schedule="cosine", warmup_epochs=0.5, ema_decay=0.99
    )

    def _run(cfg: Path, *extra: str) -> int:
        return train_main(["--config", str(cfg), "--device", "cpu", *extra])

    assert _run(preset_path) == 0
    run_dir = tmp_path / "results" / "cli_smoke_split_paper_s42"
    ckpt_ep = run_dir / "best_f1_val.pt"
    orig_state = load_checkpoint(ckpt_ep)
    orig_epoch = int(orig_state["epoch"])
    assert "live_model_state" in orig_state

    with pytest.raises(ValueError, match="already at epoch"):
        _run(preset_path, "--epochs", str(orig_epoch), "--resume", str(ckpt_ep))

    bad_rep = tmp_path / "bad_rep.json"
    bad_payload = json.loads(preset_path.read_text())
    bad_payload["subgraph_representation"]["adjacency"] = "upper_visibility"
    bad_payload["optim"]["epochs"] = 4
    bad_rep.write_text(json.dumps(bad_payload))
    with pytest.raises(ValueError, match="subgraph_representation"):
        _run(bad_rep, "--resume", str(ckpt_ep))

    legacy_ema_ckpt = tmp_path / "legacy_ema.pt"
    torch.save({k: v for k, v in orig_state.items() if k != "live_model_state"}, legacy_ema_ckpt)
    with pytest.raises(ValueError, match="--resume-from-ema"):
        _run(preset_path, "--epochs", "4", "--resume", str(legacy_ema_ckpt))

    warm_results = tmp_path / "warm_results"
    assert (
        _run(
            preset_path,
            "--results-dir",
            str(warm_results),
            "--epochs",
            "4",
            "--resume",
            str(legacy_ema_ckpt),
            "--resume-from-ema",
        )
        == 0
    )

    resumed_results = tmp_path / "resumed_results"
    assert (
        _run(
            preset_path,
            "--results-dir",
            str(resumed_results),
            "--epochs",
            "4",
            "--resume",
            str(ckpt_ep),
        )
        == 0
    )
    history = json.loads(
        (resumed_results / "cli_smoke_split_paper_s42" / "history.json").read_text()
    )
    assert [int(row["epoch"]) for row in history] == list(range(orig_epoch + 1, 5))
    assert math.isclose(history[-1]["lr"], 0.0, abs_tol=1e-9)


def test_cli_train_plateau_checkpoint_saves_post_eval_scheduler_state(tmp_path: Path) -> None:
    from cli.train import main as train_main

    h5_path = _write_cli_h5(tmp_path / "cli_train.h5", _TRAIN_LAYOUT)
    preset_path = _write_preset(
        tmp_path, h5_path, epochs=1, schedule="plateau", scheduler_patience=0
    )
    assert train_main(["--config", str(preset_path), "--device", "cpu"]) == 0
    state = load_checkpoint(tmp_path / "results" / "cli_smoke_split_paper_s42" / "best_f1_val.pt")
    assert state["scheduler_state"]["last_epoch"] == 1
