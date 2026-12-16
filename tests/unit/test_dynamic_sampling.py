from __future__ import annotations

import numpy as np
import pytest

from training.sampling import BlockShuffleSampler, DynamicPosNegSampler

pytestmark = pytest.mark.unit


def test_dynamic_sampler_determinism_composition_and_epoch_variation() -> None:
    pos, neg = np.arange(0, 20, dtype=np.int64), np.arange(20, 1020, dtype=np.int64)
    a = DynamicPosNegSampler(pos_positions=pos, neg_positions=neg, n_neg=100, seed=42)
    b = DynamicPosNegSampler(pos_positions=pos, neg_positions=neg, n_neg=100, seed=42)
    a.set_epoch(3)
    b.set_epoch(3)
    idx_a, idx_b = list(a), list(b)
    assert idx_a == idx_b and len(idx_a) == len(a) == 120
    assert set(pos.tolist()).issubset(idx_a)
    chosen_neg = np.asarray([i for i in idx_a if i >= 20])
    assert (
        chosen_neg.size == 100
        and np.unique(chosen_neg).size == 100
        and np.all(np.isin(chosen_neg, neg))
    )

    a.set_epoch(0)
    e0 = {i for i in a if i >= 20}
    a.set_epoch(1)
    e1 = {i for i in a if i >= 20}
    assert e0 != e1 and len(e0) == len(e1) == 100


def test_dynamic_sampler_ddp_sharding_and_small_epoch_padding() -> None:
    pos, neg = np.arange(0, 20, dtype=np.int64), np.arange(20, 220, dtype=np.int64)
    r0 = DynamicPosNegSampler(
        pos_positions=pos, neg_positions=neg, n_neg=51, seed=42, num_replicas=2, rank=0
    )
    r1 = DynamicPosNegSampler(
        pos_positions=pos, neg_positions=neg, n_neg=51, seed=42, num_replicas=2, rank=1
    )
    full = DynamicPosNegSampler(pos_positions=pos, neg_positions=neg, n_neg=51, seed=42)
    for s in (r0, r1, full):
        s.set_epoch(5)
    s0, s1, all_idx = list(r0), list(r1), list(full)
    assert len(s0) == len(s1) == len(r0) == 36
    assert set(s0) | set(s1) == set(all_idx)

    samplers = [
        DynamicPosNegSampler(
            pos_positions=np.array([], dtype=np.int64),
            neg_positions=np.arange(100, dtype=np.int64),
            n_neg=1,
            seed=42,
            num_replicas=4,
            rank=r,
        )
        for r in range(4)
    ]
    for s in samplers:
        s.set_epoch(0)
    slices = [list(s) for s in samplers]
    assert all(len(sl) == 1 and sl[0] == slices[0][0] for sl in slices)


def test_block_locality_and_from_labels_split() -> None:
    s = DynamicPosNegSampler(
        pos_positions=np.arange(0, 50, dtype=np.int64),
        neg_positions=np.arange(50, 2050, dtype=np.int64),
        n_neg=400,
        seed=42,
        block_size=128,
    )
    s.set_epoch(0)
    buckets = np.asarray(list(s)) // 128
    assert 1 + int(np.count_nonzero(buckets[1:] != buckets[:-1])) == np.unique(buckets).size

    labels = np.zeros((300, 2), dtype=np.uint8)
    labels[:20, 0], labels[10:30, 1] = 1, 1
    s2 = DynamicPosNegSampler.from_labels(labels, n_neg=100, seed=1, block_size=64)
    s2.set_epoch(0)
    epoch = np.asarray(list(s2))
    assert (
        len(s2) == 130
        and set(range(30)) <= set(epoch.tolist())
        and np.unique(epoch[epoch >= 30]).size == 100
    )


def test_block_shuffle_sampler_permutation_locality_and_ddp_shards() -> None:
    a = BlockShuffleSampler(num_samples=128, block_size=16, seed=3)
    b = BlockShuffleSampler(num_samples=128, block_size=16, seed=3)
    a.set_epoch(5)
    b.set_epoch(5)
    idx = np.asarray(list(a))
    assert idx.tolist() == list(b) and sorted(idx.tolist()) == list(range(128))
    for start in range(0, 128, 16):
        chunk = idx[start : start + 16]
        lo = int(chunk.min())
        assert lo % 16 == 0 and set(chunk.tolist()) == set(range(lo, lo + 16))

    s0 = BlockShuffleSampler(num_samples=101, block_size=16, seed=9, num_replicas=2, rank=0)
    s1 = BlockShuffleSampler(num_samples=101, block_size=16, seed=9, num_replicas=2, rank=1)
    s0.set_epoch(4)
    s1.set_epoch(4)
    a0, a1 = list(s0), list(s1)
    assert len(a0) == len(a1) == len(s0) == 51 and (set(a0) | set(a1)) == set(range(101))
    r0 = np.asarray(
        list(BlockShuffleSampler(num_samples=64, block_size=16, seed=11, num_replicas=2, rank=0))
    )
    r1 = np.asarray(
        list(BlockShuffleSampler(num_samples=64, block_size=16, seed=11, num_replicas=2, rank=1))
    )
    assert np.array_equal(r0 // 16, r1 // 16)
