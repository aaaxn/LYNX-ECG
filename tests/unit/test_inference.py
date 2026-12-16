from __future__ import annotations

import numpy as np
import pytest
import torch

from tests.unit.fixtures import MinimalBatch, MinimalModel
from training.inference import gather_predictions

pytestmark = [pytest.mark.unit]


def test_gather_predictions_empty_bce_and_mode_restore(monkeypatch) -> None:
    monkeypatch.setattr("training.inference.ddp.all_gather_concat", lambda t: t.detach().cpu())
    monkeypatch.setattr("training.inference.ddp.all_reduce_sum", lambda t: t)
    monkeypatch.setattr("training.inference.ddp.is_main_process", lambda: True)

    empty = gather_predictions(MinimalModel(), [], torch.device("cpu"), num_classes=3)
    assert empty.logits.shape == (0, 3) and empty.labels.shape == (0, 3) and empty.avg_loss == 0.0

    batches = [MinimalBatch(y=torch.tensor([1.0, 0.0])), MinimalBatch(y=torch.tensor([0.0, 1.0]))]
    model = MinimalModel().train()
    preds = gather_predictions(model, batches, torch.device("cpu"), num_classes=2)
    assert model.training is True
    expected = (
        torch.nn.functional.binary_cross_entropy_with_logits(
            torch.tensor(preds.logits),
            torch.tensor(preds.labels, dtype=torch.float32),
            reduction="sum",
        ).item()
        / preds.logits.size
    )
    np.testing.assert_allclose(preds.avg_loss, expected, rtol=1e-5)

    model.eval()
    gather_predictions(model, batches[:1], torch.device("cpu"), num_classes=2)
    assert model.training is False


def test_gather_predictions_failure_gates_before_prediction_collectives(monkeypatch) -> None:
    reductions: list[torch.Tensor] = []
    monkeypatch.setattr(
        "training.inference.ddp.all_reduce_sum",
        lambda t: (reductions.append(t.detach().clone()), t)[1],
    )
    monkeypatch.setattr(
        "training.inference.ddp.all_gather_concat",
        lambda _t: pytest.fail("gather followed local failure"),
    )
    monkeypatch.setattr("training.inference.ddp.is_main_process", lambda: True)

    class FailingLoader:
        def __len__(self):
            return 1

        def __iter__(self):
            raise RuntimeError("loader-sentinel")

    model = MinimalModel().train()
    with pytest.raises(RuntimeError, match="rank-local inference failed") as raised:
        gather_predictions(model, FailingLoader(), torch.device("cpu"), num_classes=2)
    assert (
        isinstance(raised.value.__cause__, RuntimeError)
        and str(raised.value.__cause__) == "loader-sentinel"
    )
    assert model.training is True and len(reductions) == 1 and reductions[0].item() == 1
