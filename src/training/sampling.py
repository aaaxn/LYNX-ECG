"""Training-epoch samplers for ECG training.

Natural sampling is the default: every epoch visits every train exam once, at
the natural class prevalence of the train split. ``BlockShuffleSampler`` is a
locality-preserving shuffle for HDF5 files larger than the page cache. It
shuffles block order and order within blocks instead of fully randomizing, so
disk reads stay inside a sliding window the OS can cache.

Dynamic sampling is the option (``sampling.mode = "dynamic_pos_neg"``):
``DynamicPosNegSampler`` builds each epoch from every positive train exam and
a fresh sample of ``n_neg`` negatives (exams with no positive class), drawn
without replacement. This is the protocol of *An Empirical Comparison of ECG
Foundation Models Across Modalities* (§3.3). Both modes tune thresholds on the
same validation split.

Both samplers are DDP-correct: all ranks derive an identical epoch index list
from ``(seed, epoch)``, then slice ``[rank::num_replicas]``.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
from torch.utils.data import Sampler


def _block_local_shuffle(
    indices: np.ndarray, block_size: int, rng: np.random.Generator
) -> np.ndarray:
    """Shuffle a list of dataset positions while keeping read locality.

    Positions are grouped by ``position // block_size``. The group order and
    the order inside each group are shuffled. Split indices are sorted, so a
    group of positions is a window of the HDF5 file that the page cache can
    serve. Returns exactly the input positions in a new order.
    """
    if block_size <= 0:
        raise ValueError(f"block_size must be > 0, got {block_size}")
    idx = np.sort(indices, kind="stable")
    if idx.size == 0:
        return idx
    bucket = idx // block_size
    starts = np.flatnonzero(np.r_[True, bucket[1:] != bucket[:-1]])
    ends = np.r_[starts[1:], idx.size]
    out = np.empty_like(idx)
    write_pos = 0
    for b in rng.permutation(starts.size):
        seg = idx[starts[b] : ends[b]]
        out[write_pos : write_pos + seg.size] = rng.permutation(seg)
        write_pos += seg.size
    return out


def _pad_and_shard(epoch_indices: np.ndarray, num_replicas: int, rank: int) -> np.ndarray:
    """Pad ``epoch_indices`` to a multiple of ``num_replicas`` and return this rank's slice."""
    per_rank = int(np.ceil(epoch_indices.size / num_replicas))
    padded_size = per_rank * num_replicas
    padding_size = padded_size - epoch_indices.size
    if padding_size > 0:
        if padding_size <= epoch_indices.size:
            pad = epoch_indices[:padding_size]
        else:
            repeats = int(np.ceil(padding_size / epoch_indices.size))
            pad = np.tile(epoch_indices, repeats)[:padding_size]
        epoch_indices = np.concatenate([epoch_indices, pad])
    return epoch_indices[rank::num_replicas]


class BlockShuffleSampler(Sampler[int]):
    """Locality-preserving shuffle over dataset positions ``[0, num_samples)``.

    A fully random shuffle over a dataset whose HDF5 backing file exceeds the
    OS page cache turns every item fetch into a random disk read (IOPS-bound).
    This sampler trades a controlled amount of shuffle randomness for read
    locality: positions are split into consecutive blocks of ``block_size``;
    each epoch shuffles the block order *and* the positions within each block.
    Reads then stay inside a sliding ~``block_size``-exam window that the page
    cache and NVMe read-ahead serve efficiently, while SGD still sees a random
    order within each window (exams are i.i.d. across file order, so the
    reduced mixing does not bias gradients at typical batch sizes).

    Dataset positions map to file order because the split indices a Dataset is
    built from are sorted ascending (see :mod:`training.splits`); position
    locality therefore is file locality. With ``num_samples <= block_size``
    this degenerates to a full shuffle.

    DDP-aware via the same "generate-then-shard" pattern as the siblings:
    identical ``(seed, epoch)`` ⇒ identical permutation on every rank, then
    each rank takes the ``[rank::num_replicas]`` slice. The stride keeps all
    ranks inside the same block window at any moment, so they share the page
    cache instead of competing for it.

    Args:
        num_samples: Dataset length; positions ``[0, num_samples)`` are yielded
            exactly once per epoch (modulo DDP padding).
        block_size: Locality window in dataset positions. Must be > 0.
        seed: Base seed; combined with the epoch number to derive the per-epoch
            RNG. Same ``(seed, epoch)`` ⇒ same permutation on every process.
        num_replicas: World size for DDP sharding (default 1 ⇒ no sharding).
        rank: Rank for DDP sharding (default 0).
    """

    def __init__(
        self,
        *,
        num_samples: int,
        block_size: int,
        seed: int,
        num_replicas: int = 1,
        rank: int = 0,
    ) -> None:
        self.num_samples = int(num_samples)
        if self.num_samples <= 0:
            raise ValueError(f"num_samples must be > 0, got {self.num_samples}")
        self.block_size = int(block_size)
        if self.block_size <= 0:
            raise ValueError(f"block_size must be > 0, got {self.block_size}")
        self.seed = int(seed)
        if self.seed < 0:
            raise ValueError(f"seed must be non-negative for BlockShuffleSampler, got {self.seed}")
        self.num_replicas = int(num_replicas)
        self.rank = int(rank)
        if self.num_replicas <= 0:
            raise ValueError(f"num_replicas must be > 0, got {self.num_replicas}")
        if not 0 <= self.rank < self.num_replicas:
            raise ValueError(
                f"rank must satisfy 0 <= rank < num_replicas, "
                f"got rank={self.rank}, num_replicas={self.num_replicas}"
            )
        self._epoch = 0
        self._epoch_indices: np.ndarray | None = None

    def set_epoch(self, epoch: int) -> None:
        """Recompute the epoch index list for ``epoch`` (called once per epoch)."""
        self._epoch = int(epoch)
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, self._epoch]))
        block_starts = np.arange(0, self.num_samples, self.block_size, dtype=np.int64)
        epoch_indices = np.empty(self.num_samples, dtype=np.int64)
        write_pos = 0
        for block in rng.permutation(block_starts.size):
            lo = int(block_starts[block])
            hi = min(lo + self.block_size, self.num_samples)
            epoch_indices[write_pos : write_pos + (hi - lo)] = lo + rng.permutation(hi - lo)
            write_pos += hi - lo

        self._epoch_indices = _pad_and_shard(epoch_indices, self.num_replicas, self.rank)

    def _ensure_built(self) -> np.ndarray:
        if self._epoch_indices is None:
            self.set_epoch(self._epoch)
        assert self._epoch_indices is not None
        return self._epoch_indices

    def __iter__(self) -> Iterator[int]:
        indices = self._ensure_built()
        return iter(int(i) for i in indices)

    def __len__(self) -> int:
        return int(np.ceil(self.num_samples / self.num_replicas))


class DynamicPosNegSampler(Sampler[int]):
    """Yield all positive positions and a fresh negative sample each epoch.

    Use :meth:``from_labels`` to split a dataset's exams into the two pools.

    Args:
        pos_positions: Dataset positions of exams with at least one positive
            class. All of them are in every epoch.
        neg_positions: Dataset positions of exams with no positive class.
        n_neg: Negatives to draw per epoch, without replacement. Must not
            exceed the number of negatives.
        seed: Base seed. The same ``(seed, epoch)`` gives the same epoch index
            list on every process.
        num_replicas: World size for DDP sharding.
        rank: Rank for DDP sharding.
        block_size: When set, the epoch is ordered by a locality-preserving
            shuffle over windows of ``block_size`` positions. The epoch
            composition does not change. ``None`` gives a fully random order.
    """

    def __init__(
        self,
        *,
        pos_positions: np.ndarray,
        neg_positions: np.ndarray,
        n_neg: int,
        seed: int,
        num_replicas: int = 1,
        rank: int = 0,
        block_size: int | None = None,
    ) -> None:
        self.pos_positions = np.ascontiguousarray(pos_positions, dtype=np.int64)
        self.neg_positions = np.ascontiguousarray(neg_positions, dtype=np.int64)
        self.n_neg = int(n_neg)
        if self.n_neg <= 0:
            raise ValueError(f"n_neg must be > 0, got {self.n_neg}")
        if self.n_neg > self.neg_positions.size:
            raise ValueError(
                f"n_neg ({self.n_neg}) exceeds the negative pool "
                f"({self.neg_positions.size}); cannot sample without replacement"
            )
        self.seed = int(seed)
        if self.seed < 0:
            raise ValueError(f"seed must be non-negative for DynamicPosNegSampler, got {self.seed}")
        self.num_replicas = int(num_replicas)
        self.rank = int(rank)
        if self.num_replicas <= 0:
            raise ValueError(f"num_replicas must be > 0, got {self.num_replicas}")
        if not 0 <= self.rank < self.num_replicas:
            raise ValueError(
                f"rank must satisfy 0 <= rank < num_replicas, "
                f"got rank={self.rank}, num_replicas={self.num_replicas}"
            )
        self.block_size = int(block_size) if block_size is not None else None
        if self.block_size is not None and self.block_size <= 0:
            raise ValueError(f"block_size must be > 0 or None, got {self.block_size}")
        self._epoch = 0
        self._epoch_indices: np.ndarray | None = None

    @classmethod
    def from_labels(
        cls,
        labels: np.ndarray,
        *,
        n_neg: int,
        seed: int,
        num_replicas: int = 1,
        rank: int = 0,
        block_size: int | None = None,
    ) -> DynamicPosNegSampler:
        """Build the sampler from ``[N, C]`` multi-hot labels in dataset order.

        An exam with at least one positive class is a positive; an exam with
        none is a negative.
        """
        labels = np.asarray(labels)
        if labels.ndim != 2:
            raise ValueError(f"labels must be [N, C], got shape {labels.shape}")
        is_pos = labels.sum(axis=1) > 0
        return cls(
            pos_positions=np.flatnonzero(is_pos),
            neg_positions=np.flatnonzero(~is_pos),
            n_neg=n_neg,
            seed=seed,
            num_replicas=num_replicas,
            rank=rank,
            block_size=block_size,
        )

    @property
    def epoch_size(self) -> int:
        """Exams per epoch over all ranks, before DDP padding."""
        return int(self.pos_positions.size + self.n_neg)

    def set_epoch(self, epoch: int) -> None:
        """Recompute the epoch index list for ``epoch`` (called once per epoch)."""
        self._epoch = int(epoch)
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, self._epoch]))
        chosen_neg = rng.choice(self.neg_positions, size=self.n_neg, replace=False)
        epoch_indices = np.concatenate([self.pos_positions, chosen_neg])
        if self.block_size is None:
            rng.shuffle(epoch_indices)
        else:
            epoch_indices = _block_local_shuffle(epoch_indices, self.block_size, rng)
        self._epoch_indices = _pad_and_shard(epoch_indices, self.num_replicas, self.rank)

    def _ensure_built(self) -> np.ndarray:
        if self._epoch_indices is None:
            self.set_epoch(self._epoch)
        assert self._epoch_indices is not None
        return self._epoch_indices

    def __iter__(self) -> Iterator[int]:
        return iter(int(i) for i in self._ensure_built())

    def __len__(self) -> int:
        return int(np.ceil(self.epoch_size / self.num_replicas))
