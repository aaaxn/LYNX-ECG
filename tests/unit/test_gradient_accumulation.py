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
        self.x, self.y = x, y

    def to(self, _device: torch.device, non_blocking: bool = False) -> _FakeBatch:
        return self


def _fake_forward(model: nn.Module, batch: _FakeBatch, device: torch.device) -> _FakeOutput:
    return _FakeOutput(logits=model(batch.x.to(device)))


def _grads(model: nn.Module) -> list[torch.Tensor]:
    return [p.grad.detach().clone() for p in model.parameters()]


def _ref_grads(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> list[torch.Tensor]:
    model.zero_grad(set_to_none=True)
    F.binary_cross_entropy_with_logits(model(x), y).backward()
    grads = _grads(model)
    model.zero_grad(set_to_none=True)
    return grads


def _split(x: torch.Tensor, y: torch.Tensor, sizes: list[int]) -> list[_FakeBatch]:
    out, i = [], 0
    for n in sizes:
        out.append(_FakeBatch(x[i : i + n], y[i : i + n]))
        i += n
    return out


@pytest.mark.parametrize("sizes", [[5, 5, 5, 5], [2, 3]])
def test_accumulated_gradients_match_full_batch_example_weighted(
    monkeypatch, sizes: list[int]
) -> None:
    monkeypatch.setattr(train, "forward_batch", _fake_forward)
    torch.manual_seed(0)
    x, y = torch.randn(sum(sizes), 4), (torch.rand(sum(sizes), 3) > 0.5).float()
    model = nn.Linear(4, 3)
    expected = _ref_grads(model, x, y)
    stats = train.run_accumulated_training_step(
        model,
        torch.optim.SGD(model.parameters(), lr=0.0),
        _split(x, y, sizes),
        torch.device("cpu"),
        F.binary_cross_entropy_with_logits,
        None,
    )
    assert [s.batch_size for s in stats] == sizes
    for exp, act in zip(expected, _grads(model), strict=True):
        assert torch.allclose(exp, act, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("window_sizes", [[3], [3, 3, 2]])
def test_one_step_and_one_clip_per_window(monkeypatch, window_sizes: list[int]) -> None:
    monkeypatch.setattr(train, "forward_batch", _fake_forward)
    torch.manual_seed(3)
    x, y = torch.randn(sum(window_sizes), 4), (torch.rand(sum(window_sizes), 2) > 0.5).float()
    model = nn.Linear(4, 2)
    ref = _ref_grads(model, x, y)
    ref_norm = torch.linalg.vector_norm(torch.stack([g.norm() for g in ref]))
    opt = torch.optim.AdamW(model.parameters(), lr=0.0)
    train.run_accumulated_training_step(
        model,
        opt,
        _split(x, y, window_sizes),
        torch.device("cpu"),
        F.binary_cross_entropy_with_logits,
        1e-3,
    )
    assert [int(opt.state[p]["step"]) for p in model.parameters()] == [1, 1]
    for exp, act in zip(ref, _grads(model), strict=True):
        torch.testing.assert_close(act, exp * 1e-3 / ref_norm, rtol=1e-4, atol=1e-9)


@pytest.mark.parametrize(("num_micro", "accum", "expected_steps"), [(10, 4, 3), (5, 1, 5)])
def test_run_train_epoch_step_accounting(
    monkeypatch, num_micro: int, accum: int, expected_steps: int
) -> None:
    monkeypatch.setattr(train, "forward_batch", _fake_forward)
    torch.manual_seed(7)
    loader = [
        _FakeBatch(torch.randn(3, 4), (torch.rand(3, 2) > 0.5).float()) for _ in range(num_micro)
    ]
    model = nn.Linear(4, 2)
    opt = MagicMock(wraps=torch.optim.SGD(model.parameters(), lr=0.0))
    cfg = OptimConfig(gradient_accumulation_steps=accum, grad_clip_norm=None)
    totals = train.run_train_epoch(
        model, opt, loader, torch.device("cpu"), F.binary_cross_entropy_with_logits, cfg, epoch=1
    )
    assert opt.step.call_count == expected_steps and totals.example_count == num_micro * 3
