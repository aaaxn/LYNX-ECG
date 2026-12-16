from __future__ import annotations

import numpy as np
import pytest

from training.sampling import DynamicPosNegSampler

pytestmark = pytest.mark.unit


def _dyn(block_size: int | None, seed: int = 42) -> DynamicPosNegSampler:
    pos = np.arange(0, 50, dtype=np.int64)
    neg = np.arange(50, 2050, dtype=np.int64)
    return DynamicPosNegSampler(
        pos_positions=pos, neg_positions=neg, n_neg=400, seed=seed, block_size=block_size
    )


def test_dynamic_block_size_visits_each_block_in_one_run():
    sampler = _dyn(block_size=128)
    sampler.set_epoch(0)
    buckets = np.asarray(list(sampler)) // 128

    n_runs = 1 + int(np.count_nonzero(buckets[1:] != buckets[:-1]))
    assert n_runs == np.unique(buckets).size


def test_from_labels_splits_exams_with_any_positive_class_from_negatives():
    labels = np.zeros((300, 2), dtype=np.uint8)
    labels[:20, 0] = 1
    labels[10:30, 1] = 1

    sampler = DynamicPosNegSampler.from_labels(labels, n_neg=100, seed=1, block_size=64)
    sampler.set_epoch(0)
    epoch = np.asarray(list(sampler))

    assert sampler.block_size == 64
    assert len(sampler) == sampler.epoch_size == 130
    assert set(range(30)) <= set(epoch.tolist())
    assert np.unique(epoch[epoch >= 30]).size == 100
