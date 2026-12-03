"""The train CLI with ``test_dataset_path: null`` trains, selects on val, and scores no test set.

A hyperparameter search runs the CLI once per trial. No trial may see a test set,
and the search follows each trial through the ``[epoch-metrics]`` lines.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from cli.train import main
from tests.integration.test_train_synthetic import _build_synthetic_h5

pytestmark = pytest.mark.integration


def test_train_without_test_set_scores_val_only(tmp_path: Path, capsys) -> None:
    h5_path = _build_synthetic_h5(tmp_path)
    split_path = tmp_path / "split.csv"
    split_path.write_text(
        "exam_id,split\n" + "".join(f"E{i:03d},{'train' if i < 6 else 'val'}\n" for i in range(8))
    )
    config = {
        "run_name": "no_test",
        "dataset_path": str(h5_path),
        "test_dataset_path": None,
        "split": "split_paper",
        "split_paths": {"split_paper": str(split_path)},
        "results_dir": str(tmp_path / "runs"),
        "model": {
            "hidden_channels": 16,
            "in_channels": 2,
            "edge_dim": 2,
            "beat_encoder": {"method": "gine", "layers": 1, "gine": {"mlp_hidden": 16}},
            "gatv2_heads": 2,
            "gatv2_layers": 1,
        },
        "optim": {
            "epochs": 2,
            "batch_size": 2,
            "eval_batch_size": 2,
            "compile": False,
            "num_workers": 0,
            "seed": 42,
        },
    }
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config))

    assert main(["--config", str(config_path), "--device", "cpu"]) == 0

    run_dir = tmp_path / "runs" / "no_test_split_paper_s42"
    assert (run_dir / "best_f1_val.pt").exists()
    assert not (run_dir / "test_metrics.json").exists()
    summary = json.loads((run_dir / "run_summary.json").read_text())
    assert summary["splits"]["test"]["exams"] == 0
    assert "test_dataset" not in summary

    history = json.loads((run_dir / "history.json").read_text())
    lines = [
        json.loads(line.removeprefix("[epoch-metrics] "))
        for line in capsys.readouterr().out.splitlines()
        if line.startswith("[epoch-metrics] ")
    ]
    assert [line["epoch"] for line in lines] == [entry["epoch"] for entry in history]
    assert [line["val/f1/macro"] for line in lines] == [entry["val/f1/macro"] for entry in history]
