from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn as nn

from training.evaluate import evaluate_loader, require_checkpoint_epoch, require_final_metrics
from training.inference import GatheredPredictions
from training.metrics import PRIMARY_METRIC_KEYS

pytestmark = pytest.mark.unit


class _Model(nn.Module):
    def forward(self, *args, **kwargs):
        raise NotImplementedError


def test_require_final_metrics_and_checkpoint_epoch_contracts() -> None:
    complete = dict(zip(PRIMARY_METRIC_KEYS, (0.5, 0.6, 0.4), strict=True))
    for missing in complete:
        with pytest.raises(ValueError, match=missing):
            require_final_metrics({k: v for k, v in complete.items() if k != missing})
    for bad in (float("nan"), "0.5", True):
        with pytest.raises(ValueError, match="f1/macro"):
            require_final_metrics({**complete, "f1/macro": bad})

    assert require_checkpoint_epoch({"epoch": 0}) == 0
    for bad_epoch in (None, -1, True):
        with pytest.raises(ValueError, match="epoch"):
            require_checkpoint_epoch({} if bad_epoch is None else {"epoch": bad_epoch})


@pytest.mark.parametrize(
    "thresholds",
    [np.array([0.2]), np.array([0.2, np.nan]), np.array([-0.1, 0.5]), float("nan"), 1.1],
)
def test_evaluate_loader_rejects_invalid_threshold_policy(monkeypatch, thresholds) -> None:
    preds = GatheredPredictions(
        logits=np.array([[0.0, 0.0]]), labels=np.array([[0, 1]]), avg_loss=0.0
    )
    monkeypatch.setattr("training.evaluate.gather_predictions", lambda *_a, **_k: preds)
    with pytest.raises(ValueError, match="threshold"):
        evaluate_loader(
            _Model(), [], torch.device("cpu"), class_names=["A", "B"], thresholds=thresholds
        )
