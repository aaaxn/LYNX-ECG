from __future__ import annotations

import numpy as np
import pytest

from training.sampling import BlockShuffleSampler

pytestmark = pytest.mark.unit


def test_yields_exact_permutation():
    sampler = BlockShuffleSampler(num_samples=100, block_size=16, seed=0)
    indices = list(sampler)
    assert sorted(indices) == list(range(100))


def test_same_seed_and_epoch_identical_across_instances():
    a = BlockShuffleSampler(num_samples=257, block_size=32, seed=7)
    b = BlockShuffleSampler(num_samples=257, block_size=32, seed=7)
    a.set_epoch(5)
    b.set_epoch(5)
    assert list(a) == list(b)


def test_block_locality_preserved():
    n, block = 128, 16
    sampler = BlockShuffleSampler(num_samples=n, block_size=block, seed=3)
    sampler.set_epoch(0)
    indices = np.asarray(list(sampler))
    for chunk_start in range(0, n, block):
        chunk = indices[chunk_start : chunk_start + block]
        lo = chunk.min()
        assert lo % block == 0, "chunk must start at a block boundary"
        assert set(chunk.tolist()) == set(range(int(lo), int(lo) + block))


def test_ddp_shards_disjoint_and_cover_everything():
    n, world = 101, 2
    shards = []
    for rank in range(world):
        s = BlockShuffleSampler(num_samples=n, block_size=16, seed=9, num_replicas=world, rank=rank)
        s.set_epoch(4)
        shards.append(list(s))
    assert (
        len(shards[0])
        == len(shards[1])
        == len(
            BlockShuffleSampler(num_samples=n, block_size=16, seed=9, num_replicas=world, rank=0)
        )
    )
    union = set(shards[0]) | set(shards[1])
    assert union == set(range(n))
    total = len(shards[0]) + len(shards[1])
    assert total == int(np.ceil(n / world)) * world


def test_ddp_ranks_stay_in_same_block_window():
    n, block, world = 64, 16, 2
    shards = []
    for rank in range(world):
        s = BlockShuffleSampler(
            num_samples=n, block_size=block, seed=11, num_replicas=world, rank=rank
        )
        s.set_epoch(0)
        shards.append(np.asarray(list(s)))
    for t in range(len(shards[0])):
        assert shards[0][t] // block == shards[1][t] // block
