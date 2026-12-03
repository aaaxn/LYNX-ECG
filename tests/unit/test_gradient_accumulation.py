"""Unit tests for example-weighted micro-batch gradient accumulation.

These exercise ``training.train.run_accumulated_training_step`` and
``run_train_epoch`` without a GPU, a real model, or a distributed job: ``forward_batch`` is
monkeypatched to run a plain ``nn.Linear`` on a trivial batch so the tests
isolate the accumulation *arithmetic*: the ``*n_i`` weighting, the single
``÷N`` normalization, the once-per-window clip/step, and the leftover partial
window, rather than the CODE100 model.

The load-bearing property: a window's accumulated gradient must equal the
gradient of the mean loss over the *concatenated* examples, i.e. weighting each
micro-batch by its example count (not ``1/num_micro_batches``). The unequal-size
leftover test is what distinguishes the two.
"""

from __future__ import annotations

from dataclasses import dataclass
from unittest.mock import MagicMock

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F  # noqa: N812

from config.train_models import OptimConfig
from training import train

pytestmark = pytest.mark.unit


@dataclass
class _FakeOutput:
    logits: torch.Tensor


class _FakeBatch:
    def __init__(self, x: torch.Tensor, y: torch.Tensor) -> None:
        self.x = x
        self.y = y

    def to(self, device: torch.device, non_blocking: bool = False) -> _FakeBatch:
        return self


def _fake_forward_batch(model: nn.Module, batch: _FakeBatch, device: torch.device) -> _FakeOutput:
    logits = model(batch.x.to(device))
    return _FakeOutput(
        logits=logits,
    )


_DEVICE = torch.device("cpu")


def _grads(model: nn.Module) -> list[torch.Tensor]:
    return [p.grad.detach().clone() for p in model.parameters()]


def _reference_mean_loss_grads(
    model: nn.Module, x: torch.Tensor, y: torch.Tensor
) -> list[torch.Tensor]:
    model.zero_grad(set_to_none=True)
    loss = F.binary_cross_entropy_with_logits(model(x), y)
    loss.backward()
    grads = _grads(model)
    model.zero_grad(set_to_none=True)
    return grads


def _split(x: torch.Tensor, y: torch.Tensor, sizes: list[int]) -> list[_FakeBatch]:
    windowed: list[_FakeBatch] = []
    start = 0
    for n in sizes:
        windowed.append(_FakeBatch(x[start : start + n], y[start : start + n]))
        start += n
    return windowed


class TestFullWindowEquivalence:
    def test_matches_true_larger_batch(self, monkeypatch):
        """Four equal micro-batches accumulate into the same gradient as one
        forward/backward over their concatenation, the memory-limited run
        reproducing the reference effective batch size."""
        monkeypatch.setattr(train, "forward_batch", _fake_forward_batch)
        torch.manual_seed(0)
        d, c, micro, accum = 4, 3, 5, 4
        n = micro * accum
        x = torch.randn(n, d)
        y = (torch.rand(n, c) > 0.5).float()

        model = nn.Linear(d, c)
        expected = _reference_mean_loss_grads(model, x, y)

        window = _split(x, y, [micro] * accum)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
        stats = train.run_accumulated_training_step(
            model, optimizer, window, _DEVICE, F.binary_cross_entropy_with_logits, None
        )
        got = _grads(model)

        assert len(stats) == accum
        assert sum(s.batch_size for s in stats) == n
        for exp, act in zip(expected, got, strict=True):
            assert torch.allclose(exp, act, atol=1e-6, rtol=1e-5)


class TestLeftoverPartialWindow:
    def test_unequal_micro_batches_are_example_weighted(self, monkeypatch):
        """A leftover window of *unequal* micro-batches (2 then 3) must weight by
        example count: its gradient equals the mean over the 5 concatenated
        examples. A naive ``1/num_micro_batches`` average would be wrong here."""
        monkeypatch.setattr(train, "forward_batch", _fake_forward_batch)
        torch.manual_seed(1)
        d, c = 4, 2
        x = torch.randn(5, d)
        y = (torch.rand(5, c) > 0.5).float()

        model = nn.Linear(d, c)
        expected = _reference_mean_loss_grads(model, x, y)

        window = _split(x, y, [2, 3])
        optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
        stats = train.run_accumulated_training_step(
            model, optimizer, window, _DEVICE, F.binary_cross_entropy_with_logits, None
        )
        got = _grads(model)

        assert [s.batch_size for s in stats] == [2, 3]
        for exp, act in zip(expected, got, strict=True):
            assert torch.allclose(exp, act, atol=1e-6, rtol=1e-5)


class TestOptimizerStepAccounting:
    @pytest.mark.parametrize("window_sizes", [[3], [3, 3], [3, 3, 2]])
    def test_one_step_and_one_clip_of_the_window_gradient(self, monkeypatch, window_sizes):
        """A window discards stale gradients, takes exactly one optimizer step, and
        clips the whole window's mean gradient once (not each micro-batch)."""
        monkeypatch.setattr(train, "forward_batch", _fake_forward_batch)
        torch.manual_seed(3)
        d, c, clip = 4, 2, 1e-3
        n = sum(window_sizes)
        x = torch.randn(n, d)
        y = (torch.rand(n, c) > 0.5).float()
        model = nn.Linear(d, c)
        reference = _reference_mean_loss_grads(model, x, y)
        ref_norm = torch.linalg.vector_norm(torch.stack([g.norm() for g in reference]))
        for p in model.parameters():
            p.grad = torch.full_like(p, 1e3)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.0)

        train.run_accumulated_training_step(
            model,
            optimizer,
            _split(x, y, window_sizes),
            _DEVICE,
            F.binary_cross_entropy_with_logits,
            clip,
        )

        assert [int(optimizer.state[p]["step"]) for p in model.parameters()] == [1, 1]
        for exp, act in zip(reference, _grads(model), strict=True):
            torch.testing.assert_close(act, exp * clip / ref_norm, rtol=1e-4, atol=1e-9)


class TestRunTrainEpoch:
    def _loader(self, num_micro: int, per: int, d: int, c: int) -> list[_FakeBatch]:
        torch.manual_seed(7)
        return [
            _FakeBatch(torch.randn(per, d), (torch.rand(per, c) > 0.5).float())
            for _ in range(num_micro)
        ]

    def test_steps_and_ema_once_per_window_with_partial(self, monkeypatch):
        """10 micro-batches at accumulation=4 -> 3 optimizer steps (windows
        [4, 4, 2]) and 3 EMA updates; totals count all 10 forward passes and all
        examples."""
        monkeypatch.setattr(train, "forward_batch", _fake_forward_batch)
        d, c, per = 4, 2, 3
        loader = self._loader(10, per, d, c)
        model = nn.Linear(d, c)
        optimizer = MagicMock(wraps=torch.optim.SGD(model.parameters(), lr=0.0))
        ema = MagicMock()
        cfg = OptimConfig(gradient_accumulation_steps=4, grad_clip_norm=None)

        totals = train.run_train_epoch(
            model, optimizer, loader, _DEVICE, F.binary_cross_entropy_with_logits, cfg, ema, epoch=1
        )

        assert optimizer.step.call_count == 3
        assert ema.update.call_count == 3
        assert totals.example_count == 10 * per

    def test_accumulation_one_steps_per_micro_batch(self, monkeypatch):
        monkeypatch.setattr(train, "forward_batch", _fake_forward_batch)
        d, c, per = 4, 2, 3
        loader = self._loader(5, per, d, c)
        model = nn.Linear(d, c)
        optimizer = MagicMock(wraps=torch.optim.SGD(model.parameters(), lr=0.0))
        ema = MagicMock()
        cfg = OptimConfig(gradient_accumulation_steps=1, grad_clip_norm=None)

        totals = train.run_train_epoch(
            model, optimizer, loader, _DEVICE, F.binary_cross_entropy_with_logits, cfg, ema, epoch=1
        )

        assert optimizer.step.call_count == 5
        assert ema.update.call_count == 5
        assert totals.example_count == 5 * per
