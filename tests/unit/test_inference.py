from __future__ import annotations

import pytest
import torch

from tests.unit.fixtures import MinimalBatch, MinimalModel

pytestmark = [pytest.mark.unit]


def test_gather_predictions_empty_loader(monkeypatch):
    from training.inference import gather_predictions

    monkeypatch.setattr("training.inference.ddp.all_gather_concat", lambda t: t.detach().cpu())
    monkeypatch.setattr("training.inference.ddp.all_reduce_sum", lambda t: t)
    monkeypatch.setattr("training.inference.ddp.is_main_process", lambda: True)

    preds = gather_predictions(MinimalModel(), [], torch.device("cpu"), num_classes=3)

    assert preds.logits.shape == (0, 3)
    assert preds.labels.shape == (0, 3)
    assert preds.avg_loss == 0.0


def test_gather_predictions_loss_matches_bce(monkeypatch):
    import numpy as np

    from training.inference import gather_predictions

    monkeypatch.setattr("training.inference.ddp.all_gather_concat", lambda t: t.detach().cpu())
    monkeypatch.setattr("training.inference.ddp.all_reduce_sum", lambda t: t)
    monkeypatch.setattr("training.inference.ddp.is_main_process", lambda: True)

    batches = [
        MinimalBatch(y=torch.tensor([1.0, 0.0])),
        MinimalBatch(y=torch.tensor([0.0, 1.0])),
    ]
    preds = gather_predictions(MinimalModel(), batches, torch.device("cpu"), num_classes=2)

    logits_t = torch.tensor(preds.logits)
    labels_t = torch.tensor(preds.labels, dtype=torch.float32)
    expected = (
        torch.nn.functional.binary_cross_entropy_with_logits(
            logits_t, labels_t, reduction="sum"
        ).item()
        / logits_t.numel()
    )
    np.testing.assert_allclose(preds.avg_loss, expected, rtol=1e-5)


def test_gather_predictions_restores_training_mode(monkeypatch):
    from training.inference import gather_predictions

    monkeypatch.setattr("training.inference.ddp.all_gather_concat", lambda t: t.detach().cpu())
    monkeypatch.setattr("training.inference.ddp.all_reduce_sum", lambda t: t)
    monkeypatch.setattr("training.inference.ddp.is_main_process", lambda: True)

    batches = [MinimalBatch(y=torch.tensor([1.0, 0.0]))]

    model = MinimalModel()
    model.train()
    gather_predictions(model, batches, torch.device("cpu"), num_classes=2)
    assert model.training is True

    model.eval()
    gather_predictions(model, batches, torch.device("cpu"), num_classes=2)
    assert model.training is False


def test_gather_predictions_failure_gates_before_prediction_collectives(monkeypatch):
    from training.inference import gather_predictions

    reductions: list[torch.Tensor] = []

    def record_reduction(tensor):
        reductions.append(tensor.detach().clone())
        return tensor

    monkeypatch.setattr("training.inference.ddp.all_reduce_sum", record_reduction)
    monkeypatch.setattr(
        "training.inference.ddp.all_gather_concat",
        lambda tensor: pytest.fail("prediction gather followed failed local inference"),
    )
    monkeypatch.setattr("training.inference.ddp.is_main_process", lambda: True)

    class FailingLoader:
        def __len__(self):
            return 1

        def __iter__(self):
            raise RuntimeError("loader-sentinel")

    model = MinimalModel()
    model.train()
    with pytest.raises(RuntimeError, match="rank-local inference failed") as raised:
        gather_predictions(
            model,
            FailingLoader(),
            torch.device("cpu"),
            num_classes=2,
        )

    assert isinstance(raised.value.__cause__, RuntimeError)
    assert str(raised.value.__cause__) == "loader-sentinel"
    assert model.training is True
    assert len(reductions) == 1
    assert reductions[0].shape == ()
    assert reductions[0].item() == 1
