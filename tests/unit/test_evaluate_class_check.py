from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

from config.train_models import SubgraphRepresentationConfig
from training.evaluate import EvalReport, evaluate_test

pytestmark = pytest.mark.unit


class _StubModel(nn.Module):
    def forward(self, *args, **kwargs):
        raise NotImplementedError


def _write_ckpt(path: Path, class_names: list[str], thresholds: torch.Tensor) -> None:
    state = {
        "model_state": {},
        "optimizer_state": {},
        "scheduler_state": {},
        "epoch": 0,
        "metrics": {},
        "symmetrize_edges": False,
        "subgraph_representation": SubgraphRepresentationConfig().model_dump(),
        "thresholds": thresholds,
        "class_names": class_names,
    }
    torch.save(state, path)


def _complete_report() -> EvalReport:
    return EvalReport(
        metrics={"f1/macro": 0.5, "auroc/macro": 0.6, "pr_auc/macro": 0.4},
        avg_loss=0.0,
        thresholds=np.array([0.3, 0.4, 0.5]),
    )


def _stub_complete_evaluation(monkeypatch) -> None:
    monkeypatch.setattr(
        "training.evaluate.evaluate_loader",
        lambda *_args, **_kwargs: _complete_report(),
    )


def test_evaluate_test_rejects_class_name_mismatch(tmp_path: Path) -> None:
    ckpt = tmp_path / "best.pt"
    _write_ckpt(ckpt, ["A", "B", "C"], torch.tensor([0.3, 0.4, 0.5]))

    with pytest.raises(ValueError, match="class_names do not match"):
        evaluate_test(
            model=_StubModel(),
            test_loader=[],
            ckpt_path=ckpt,
            class_names=["A", "C", "B"],
            device=torch.device("cpu"),
        )


def test_evaluate_test_rejects_checkpoint_without_class_names(tmp_path: Path, monkeypatch) -> None:
    ckpt = tmp_path / "legacy.pt"
    state = {
        "model_state": {},
        "optimizer_state": {},
        "scheduler_state": {},
        "epoch": 0,
        "metrics": {},
        "symmetrize_edges": False,
        "subgraph_representation": SubgraphRepresentationConfig().model_dump(),
        "thresholds": torch.tensor([0.3, 0.4, 0.5]),
    }
    torch.save(state, ckpt)
    _stub_complete_evaluation(monkeypatch)

    with pytest.raises(ValueError, match="class_names do not match"):
        evaluate_test(
            model=_StubModel(),
            test_loader=[],
            ckpt_path=ckpt,
            class_names=["X", "Y", "Z"],
            device=torch.device("cpu"),
        )


def test_evaluate_test_rejects_missing_per_class_thresholds(tmp_path: Path) -> None:
    ckpt = tmp_path / "missing-thresholds.pt"
    state = {
        "model_state": {},
        "optimizer_state": {},
        "scheduler_state": {},
        "epoch": 0,
        "metrics": {},
        "symmetrize_edges": False,
        "subgraph_representation": SubgraphRepresentationConfig().model_dump(),
        "class_names": ["A", "B", "C"],
    }
    torch.save(state, ckpt)

    with pytest.raises(ValueError, match="no per-class thresholds"):
        evaluate_test(
            model=_StubModel(),
            test_loader=[],
            ckpt_path=ckpt,
            class_names=["A", "B", "C"],
            device=torch.device("cpu"),
        )


@pytest.mark.parametrize(("rank", "writes"), [(0, True), (1, False)])
def test_only_rank_0_writes_test_metrics(tmp_path: Path, monkeypatch, rank, writes) -> None:
    ckpt = tmp_path / "best.pt"
    _write_ckpt(ckpt, ["A", "B", "C"], torch.tensor([0.3, 0.4, 0.5]))
    _stub_complete_evaluation(monkeypatch)
    monkeypatch.setattr("training.ddp.rank", lambda: rank)
    out_json = tmp_path / "run" / "test_metrics.json"

    metrics = evaluate_test(
        model=_StubModel(),
        test_loader=[],
        ckpt_path=ckpt,
        class_names=["A", "B", "C"],
        device=torch.device("cpu"),
        out_json=out_json,
    )

    assert metrics == _complete_report().metrics
    assert out_json.exists() is writes
    if writes:
        assert json.loads(out_json.read_text())["metrics"] == metrics
