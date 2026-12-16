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


def _write_ckpt(
    path: Path, *, class_names: list[str] | None, thresholds: torch.Tensor | None
) -> None:
    state: dict = {
        "model_state": {},
        "optimizer_state": {},
        "scheduler_state": {},
        "epoch": 0,
        "metrics": {},
        "subgraph_representation": SubgraphRepresentationConfig().model_dump(),
    }
    if class_names is not None:
        state["class_names"] = class_names
    if thresholds is not None:
        state["thresholds"] = thresholds
    torch.save(state, path)


@pytest.mark.parametrize(
    ("ckpt_classes", "ckpt_th", "eval_classes", "match"),
    [
        (
            ["A", "B", "C"],
            torch.tensor([0.3, 0.4, 0.5]),
            ["A", "C", "B"],
            "class_names do not match",
        ),
        (None, torch.tensor([0.3, 0.4, 0.5]), ["X", "Y", "Z"], "class_names do not match"),
        (["A", "B", "C"], None, ["A", "B", "C"], "no per-class thresholds"),
    ],
)
def test_evaluate_test_rejects_invalid_checkpoint_metadata(
    tmp_path: Path, ckpt_classes, ckpt_th, eval_classes, match: str
) -> None:
    ckpt = tmp_path / "ckpt.pt"
    _write_ckpt(ckpt, class_names=ckpt_classes, thresholds=ckpt_th)
    with pytest.raises(ValueError, match=match):
        evaluate_test(
            model=_StubModel(),
            test_loader=[],
            ckpt_path=ckpt,
            class_names=eval_classes,
            device=torch.device("cpu"),
        )


@pytest.mark.parametrize(("rank", "writes"), [(0, True), (1, False)])
def test_only_rank_0_writes_test_metrics(
    tmp_path: Path, monkeypatch, rank: int, writes: bool
) -> None:
    ckpt = tmp_path / "best.pt"
    _write_ckpt(ckpt, class_names=["A", "B", "C"], thresholds=torch.tensor([0.3, 0.4, 0.5]))
    report = EvalReport(
        metrics={"f1/macro": 0.5, "auroc/macro": 0.6, "pr_auc/macro": 0.4},
        avg_loss=0.0,
        thresholds=np.array([0.3, 0.4, 0.5]),
    )
    monkeypatch.setattr("training.evaluate.evaluate_loader", lambda *_a, **_k: report)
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
    assert metrics == report.metrics and out_json.exists() is writes
    if writes:
        assert json.loads(out_json.read_text())["metrics"] == metrics
