from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from config.train_models import SamplingConfig
from training.sampling import DynamicPosNegSampler
from training.train import _training_loss


@pytest.mark.unit
def test_cyclic_ipw_is_opt_in() -> None:
    assert SamplingConfig().model_dump() == {"mode": "natural", "n_neg": None}
    with pytest.raises(ValueError, match="cyclic_ipw"):
        SamplingConfig(cyclic_ipw=True)
    assert isinstance(
        _training_loss(cast(DataLoader[Any], SimpleNamespace(sampler=None))),
        torch.nn.BCEWithLogitsLoss,
    )
    sampler = DynamicPosNegSampler.from_labels(np.zeros((5, 2)), n_neg=3, seed=8)
    assert isinstance(
        _training_loss(cast(DataLoader[Any], SimpleNamespace(sampler=sampler))),
        torch.nn.BCEWithLogitsLoss,
    )


@pytest.mark.unit
@pytest.mark.parametrize("n_neg", [1, 2, 3, 4, 5, 6, 7])
def test_cyclic_ipw_exact_multi_label_loss_and_gradient(n_neg: int) -> None:
    torch.manual_seed(9)
    target = torch.zeros(10, 2)
    target[:3] = torch.tensor([[1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    logits = torch.randn_like(target, requires_grad=True)
    sampler = DynamicPosNegSampler.from_labels(
        target.numpy(), n_neg=n_neg, seed=217, cyclic_ipw=True, block_size=3
    )
    loss_fn = _training_loss(cast(DataLoader[Any], SimpleNamespace(sampler=sampler)))
    values = []
    for epoch in range(1, 8):
        sampler.set_epoch(epoch)
        idx = list(sampler)
        assert len(idx) == len(set(idx)) == 3 + n_neg
        loss = loss_fn(logits[idx], target[idx])
        pieces = sum(len(b) * loss_fn(logits[b], target[b]) for b in (idx[:1], idx[1:]))
        torch.testing.assert_close(pieces / len(idx), loss)
        values.append(loss)
    expected = torch.nn.functional.binary_cross_entropy_with_logits(logits, target)
    actual = torch.stack(values).mean()
    torch.testing.assert_close(expected, actual)
    torch.testing.assert_close(
        torch.autograd.grad(actual, logits)[0], torch.autograd.grad(expected, logits)[0]
    )


@pytest.mark.unit
@pytest.mark.parametrize("world", [1, 2, 3, 4, 17])
@pytest.mark.parametrize("block", [None, 1, 3, 20])
def test_cyclic_ipw_resume_shards_locality_and_coverage(world: int, block: int | None) -> None:
    y = np.zeros((13, 3))
    y[1, 1] = 1
    y[5, :] = 1

    def create(w: int, r: int) -> DynamicPosNegSampler:
        return DynamicPosNegSampler.from_labels(
            y, n_neg=4, seed=6, cyclic_ipw=True, block_size=block, rank=r, num_replicas=w
        )

    original = create(1, 0)
    ranks = [create(world, r) for r in range(world)]
    seen: list[set[int]] = []
    for epoch in (7, 8, 9, 10, 11, 12, 13):
        original.set_epoch(epoch)
        shards = []
        for rank, sampler in enumerate(ranks):
            sampler.set_epoch(epoch)
            again = create(world, rank)
            again.set_epoch(epoch)
            assert list(sampler) == list(again)
            assert len(list(sampler)) == len(sampler) == math.ceil(6 / world)
            shards.append(list(sampler))
        indices = np.array(shards).T.ravel()
        assert set(indices) == set(original)
        if 6 % world == 0:
            assert list(indices) == list(original)
        if block:
            buckets = indices // block
            assert np.unique(buckets).size == 1 + np.count_nonzero(np.diff(buckets))
        seen.append(set(int(i) for i in indices))
        if len(seen) >= 3:
            assert set.union(*seen[-3:]) == set(range(len(y)))
