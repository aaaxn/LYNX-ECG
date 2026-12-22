from __future__ import annotations

import numpy as np
import pytest
import torch
from torch.nn.functional import binary_cross_entropy_with_logits

from lynx_ecg.training.loop import training_loss
from lynx_ecg.training.sampling import DynamicPosNegSampler, NaturalSampler

pytestmark = pytest.mark.unit

LABELS = np.zeros((60, 3), dtype=np.uint8)
LABELS[5, 0] = LABELS[17, 1:] = LABELS[40, :] = 1
POSITIVE = {5, 17, 40}


def _epoch(sampler, epoch: int) -> list[int]:
    sampler.set_epoch(epoch)
    return list(sampler)


@pytest.mark.parametrize("block", [None, 16])
def test_natural_epochs_are_permutations_that_depend_on_seed_and_epoch(block) -> None:
    sampler = NaturalSampler(60, seed=3, block=block)
    first, second = _epoch(sampler, 1), _epoch(sampler, 2)
    assert sorted(first) == sorted(second) == list(range(60)) and first != second
    assert _epoch(NaturalSampler(60, seed=3, block=block), 1) == first
    assert _epoch(NaturalSampler(60, seed=4, block=block), 1) != first


@pytest.mark.parametrize("cyclic", [False, True])
def test_dynamic_epochs_have_every_positive_and_new_negatives(cyclic: bool) -> None:
    sampler = DynamicPosNegSampler(LABELS, 19, seed=3, cyclic=cyclic)
    epochs = [_epoch(sampler, epoch) for epoch in range(1, 5)]
    assert all(len(set(epoch)) == len(epoch) == len(sampler) == 22 for epoch in epochs)
    assert all(set(epoch) > POSITIVE for epoch in epochs)
    assert set(epochs[0]) != set(epochs[1])
    if cyclic:
        assert set().union(*epochs[:3]) == set(range(60))
    with pytest.raises(ValueError, match="only 57 exams are negative"):
        DynamicPosNegSampler(LABELS, 58, seed=3)


@pytest.mark.parametrize("cyclic", [None, False, True])
@pytest.mark.parametrize("ranks", [2, 3, 17])
def test_ranks_share_an_epoch_and_blocks_stay_together(cyclic: bool | None, ranks: int) -> None:
    def create(**options):
        if cyclic is None:
            return NaturalSampler(60, seed=6, block=8, **options)
        return DynamicPosNegSampler(LABELS, 20, cyclic=cyclic, seed=6, block=8, **options)

    whole = _epoch(create(), 7)
    shares = [_epoch(create(num_replicas=ranks, rank=rank), 7) for rank in range(ranks)]
    assert {len(share) for share in shares} == {-(-len(whole) // ranks)}
    assert set().union(*shares) == set(whole)
    blocks = np.array(whole) // 8
    assert np.count_nonzero(np.diff(blocks)) + 1 == np.unique(blocks).size


@pytest.mark.parametrize("n_neg", [1, 3, 4, 7])
def test_cyclic_weights_give_the_loss_and_gradient_of_all_exams(n_neg: int) -> None:
    torch.manual_seed(9)
    target = torch.zeros(10, 2)
    target[:3] = torch.tensor([[1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    logits = torch.randn_like(target, requires_grad=True)
    sampler = DynamicPosNegSampler(target.numpy(), n_neg, seed=217, cyclic=True, block=3)
    loss = training_loss(sampler)
    epochs = [_epoch(sampler, epoch) for epoch in range(1, 8)]
    mean = torch.stack([loss(logits[epoch], target[epoch]) for epoch in epochs]).mean()
    expected = binary_cross_entropy_with_logits(logits, target)
    torch.testing.assert_close(mean, expected)
    torch.testing.assert_close(
        torch.autograd.grad(mean, logits)[0], torch.autograd.grad(expected, logits)[0]
    )


def test_only_cyclic_epochs_are_weighted() -> None:
    for sampler in (NaturalSampler(60, seed=0), DynamicPosNegSampler(LABELS, 9, seed=0)):
        assert training_loss(sampler) is binary_cross_entropy_with_logits
