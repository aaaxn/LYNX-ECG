"""Unit tests for ``training.sampling.BlockShuffleSampler``.

The sampler trades full shuffle randomness for HDF5 read locality: dataset
positions are split into consecutive blocks; each epoch shuffles the block
order and the order within each block. DDP correctness follows the same
"generate-then-shard" pattern as the sibling samplers.
"""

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
    """Cross-rank determinism: same (seed, epoch) => same permutation."""
    a = BlockShuffleSampler(num_samples=257, block_size=32, seed=7)
    b = BlockShuffleSampler(num_samples=257, block_size=32, seed=7)
    a.set_epoch(5)
    b.set_epoch(5)
    assert list(a) == list(b)


def test_different_epochs_differ():
    sampler = BlockShuffleSampler(num_samples=200, block_size=32, seed=7)
    sampler.set_epoch(1)
    first = list(sampler)
    sampler.set_epoch(2)
    second = list(sampler)
    assert first != second
    assert sorted(first) == sorted(second)


def test_block_locality_preserved():
    """Each consecutive output chunk of block length covers exactly one block's
    positions, the property that turns random disk reads into windowed ones."""
    n, block = 128, 16
    sampler = BlockShuffleSampler(num_samples=n, block_size=block, seed=3)
    sampler.set_epoch(0)
    indices = np.asarray(list(sampler))
    for chunk_start in range(0, n, block):
        chunk = indices[chunk_start : chunk_start + block]
        lo = chunk.min()
        assert lo % block == 0, "chunk must start at a block boundary"
        assert set(chunk.tolist()) == set(range(int(lo), int(lo) + block))


def test_degenerates_to_full_shuffle_when_block_covers_all():
    """num_samples <= block_size: a single block => plain full permutation."""
    sampler = BlockShuffleSampler(num_samples=20, block_size=64, seed=2)
    indices = list(sampler)
    assert sorted(indices) == list(range(20))
    assert indices != list(range(20)), "must actually shuffle"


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
    """The [rank::num_replicas] stride must interleave ranks within each block
    window so all ranks share the page cache instead of fighting it."""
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


def test_iter_without_set_epoch_uses_epoch_zero():
    sampler = BlockShuffleSampler(num_samples=30, block_size=8, seed=5)
    implicit = list(sampler)
    sampler.set_epoch(0)
    explicit = list(sampler)
    assert implicit == explicit


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"num_samples": 0, "block_size": 8, "seed": 0}, "num_samples"),
        ({"num_samples": 10, "block_size": 0, "seed": 0}, "block_size"),
        ({"num_samples": 10, "block_size": 8, "seed": -1}, "seed"),
        ({"num_samples": 10, "block_size": 8, "seed": 0, "num_replicas": 0}, "num_replicas"),
        ({"num_samples": 10, "block_size": 8, "seed": 0, "num_replicas": 2, "rank": 2}, "rank"),
    ],
)
def test_invalid_args_rejected(kwargs, match):
    with pytest.raises(ValueError, match=match):
        BlockShuffleSampler(**kwargs)
