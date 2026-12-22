from __future__ import annotations

import json
from pathlib import Path

import pytest

from lynx_ecg.cli.build import main as build_main
from lynx_ecg.cli.qa import main as qa_main

pytestmark = pytest.mark.smoke


def test_smoke_build_ptbxl_200(tmp_path, ecg_datasets_root):
    if not (
        ecg_datasets_root / "ptbxl/physionet.org/files/ptb-xl/1.0.3/ptbxl_database.csv"
    ).exists():
        pytest.skip("PTB-XL metadata not found")
    cfg = Path(__file__).resolve().parents[2] / "configs/dataset/ptbxl_smoke.json"
    repo = tmp_path / "repo"
    repo.mkdir()
    assert build_main(["--config", str(cfg), "--repo-root", str(repo), "--jobs", "1"]) == 0
    (h5_path,) = (repo / "graph_datasets/ptbxl").glob("*.h5")
    assert qa_main(["--h5", str(h5_path)]) == 0
    (rep_dir,) = (repo / "reports").iterdir()
    payload = json.loads((rep_dir / "report.json").read_text())
    c = payload["counts"]
    assert (
        payload["dataset_source"] == "ptbxl"
        and c["n_exams_seen"] == 200
        and c["n_exams_kept"] >= 95
        and c["n_graphs_written"] >= 800
    )
