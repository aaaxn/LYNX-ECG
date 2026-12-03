from __future__ import annotations

import pytest
import torch

from training import ddp

pytestmark = pytest.mark.unit


def test_all_reduce_sum_noops_when_not_distributed(monkeypatch):
    monkeypatch.setattr(ddp, "is_distributed", lambda: False)
    values = torch.tensor([2.0, 3.0])

    out = ddp.all_reduce_sum(values)

    assert out is values
    assert torch.equal(out, torch.tensor([2.0, 3.0]))


def test_all_reduce_sum_calls_distributed_sum(monkeypatch):
    monkeypatch.setattr(ddp, "is_distributed", lambda: True)
    calls = {}

    def fake_all_reduce(tensor, op):
        calls["op"] = op
        tensor.add_(torch.tensor([5.0, 7.0]))

    monkeypatch.setattr(ddp.dist, "all_reduce", fake_all_reduce)
    values = torch.tensor([2.0, 3.0])

    out = ddp.all_reduce_sum(values)

    assert out is values
    assert torch.equal(out, torch.tensor([7.0, 10.0]))
    assert calls["op"] == ddp.dist.ReduceOp.SUM


def test_wrap_model_noops_when_not_distributed(monkeypatch):
    monkeypatch.setattr(ddp, "is_distributed", lambda: False)
    model = torch.nn.Linear(2, 2)

    assert ddp.wrap_model(model) is model


def _capture_ddp_kwargs(monkeypatch) -> dict:
    captured: dict = {}

    def fake_ddp(model, **kwargs):
        captured.update(kwargs)
        return model

    monkeypatch.setattr(ddp, "is_distributed", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.nn.parallel, "DistributedDataParallel", fake_ddp)
    return captured


@pytest.mark.parametrize(
    ("kwargs", "find_unused", "static_graph"),
    [
        pytest.param({}, False, True, id="default-static"),
        pytest.param({"find_unused_parameters": True}, True, False, id="find-unused-not-static"),
        pytest.param({"static_graph": False}, False, False, id="compile-forces-dynamic"),
    ],
)
def test_wrap_model_reducer_flags(monkeypatch, kwargs, find_unused, static_graph):
    """find_unused=False implies a static graph unless the caller (torch.compile)
    forces it off; a per-batch-varying graph must never be static."""
    captured = _capture_ddp_kwargs(monkeypatch)

    ddp.wrap_model(torch.nn.Linear(2, 2), **kwargs)

    assert captured["find_unused_parameters"] is find_unused
    assert captured["static_graph"] is static_graph
    assert captured["gradient_as_bucket_view"] is True
