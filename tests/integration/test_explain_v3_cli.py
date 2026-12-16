from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.optim.lr_scheduler import ReduceLROnPlateau

from config.train_models import SubgraphRepresentationConfig
from models.hier_model import LynxECGModel
from tests.fixtures.synthetic_graph_hdf5 import write_current_hdf5
from tests.unit.fixtures import OTHER_FILE_SPLIT_RECORD
from training.checkpoint import save_checkpoint
from training.hdf5_meta import read_hdf5_meta

pytestmark = pytest.mark.integration


def test_explain_v3_cli_runs_all_six_analyses(tmp_path: Path) -> None:
    from explain_v3 import main as explain_main

    names = ("1dAVb", "RBBB", "LBBB", "SB", "AF", "ST")
    h5 = write_current_hdf5(
        tmp_path / "code.h5", n_exams=2, label_names=names, n_beats=3, graph_leads=(0, 1)
    )
    torch.manual_seed(0)
    model = LynxECGModel(
        num_classes=6,
        num_leads=2,
        hidden_channels=16,
        beat_encoder_layers=1,
        beat_encoder_mlp_hidden=32,
        beat_encoder_heads=2,
        axial_layers=1,
        axial_lead_layers=1,
        axial_heads=2,
    )
    opt = torch.optim.AdamW(model.parameters())
    ckpt = tmp_path / "v3.pt"
    save_checkpoint(
        ckpt,
        model=model,
        optimizer=opt,
        scheduler=ReduceLROnPlateau(opt, mode="max"),
        epoch=1,
        metric_dict={"f1/macro": 0.5},
        thresholds=np.full(6, 0.5),
        class_names=list(names),
        dataset_fingerprint=read_hdf5_meta(h5).fingerprint,
        subgraph_representation=SubgraphRepresentationConfig(),
        split_record=OTHER_FILE_SPLIT_RECORD,
    )
    out = tmp_path / "explain.json"
    assert (
        explain_main(
            [
                "--ckpt",
                str(ckpt),
                "--dataset",
                str(h5),
                "--limit",
                "1",
                "--ig-steps",
                "4",
                "--device",
                "cpu",
                "--output",
                str(out),
            ]
        )
        == 0
    )
    report = json.loads(out.read_text())
    assert report["n_exams"] == 1
    assert report["max_timeline_logit_parity"] < 1e-4
    assert report["max_lead_factorization_gap"] < 1e-4
    assert set(report["exams"][0]) >= {
        "attention",
        "ig",
        "node_time",
        "region_shapley",
        "rhythm",
        "lead_shapley",
    }
