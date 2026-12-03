"""Unit tests for the class-name guard in ``evaluate_test``.

The guard prevents a checkpoint's per-class thresholds from being silently
applied to a different class ordering at test time.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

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
