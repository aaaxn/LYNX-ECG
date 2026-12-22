"""The order of the training exams in each epoch, and its shares for distributed training."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
from torch.utils.data import Sampler

from lynx_ecg.config.training import SamplingConfig
from lynx_ecg.training import ddp


def _shuffle_blocks(positions: np.ndarray, block: int, rng: np.random.Generator) -> np.ndarray:
    """Shuffle the blocks and the exams inside each one, so that reads stay near on disk."""
    positions = np.sort(positions)
    starts = np.flatnonzero(np.diff(positions // block, prepend=-1))
    blocks = np.split(positions, starts[1:])
    return np.concatenate([rng.permutation(blocks[i]) for i in rng.permutation(len(blocks))])


class EpochSampler(Sampler[int]):
    """Base of the samplers: ``set_epoch`` draws an order that depends on the seed and epoch only."""

    epoch_size: int

    def __init__(
        self, *, seed: int, block: int | None = None, num_replicas: int = 1, rank: int = 0
    ) -> None:
        self.seed, self.block = seed, block
        self.num_replicas, self.rank = num_replicas, rank
        self.epoch = 0

    def _draw(self, rng: np.random.Generator) -> np.ndarray:
        raise NotImplementedError

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return -(-self.epoch_size // self.num_replicas)

    def __iter__(self) -> Iterator[int]:
        rng = np.random.default_rng([self.seed, self.epoch])
        order = np.resize(self._draw(rng), len(self) * self.num_replicas)
        return iter(order[self.rank :: self.num_replicas].tolist())


class NaturalSampler(EpochSampler):
    """Every exam once per epoch."""

    def __init__(self, num_exams: int, **options) -> None:
        super().__init__(**options)
        self.epoch_size = num_exams

    def _draw(self, rng: np.random.Generator) -> np.ndarray:
        return _shuffle_blocks(np.arange(self.epoch_size), self.block or self.epoch_size, rng)


class DynamicPosNegSampler(EpochSampler):
    """Every positive exam and ``n_neg`` negatives per epoch.

    The negatives are a new draw, or with ``cyclic`` the next ones of a fixed shuffled ring.
    """

    def __init__(self, labels: np.ndarray, n_neg: int, *, cyclic: bool = False, **options) -> None:
        super().__init__(**options)
        positive = labels.any(axis=1)
        self.positives, self.negatives = np.flatnonzero(positive), np.flatnonzero(~positive)
        if n_neg > self.negatives.size:
            raise ValueError(f"n_neg is {n_neg}, but only {self.negatives.size} exams are negative")
        self.n_neg, self.cyclic = n_neg, cyclic
        self.epoch_size = self.positives.size + n_neg
        if cyclic:
            self.negatives = np.random.default_rng([self.seed, 0, 1]).permutation(self.negatives)

    def _draw(self, rng: np.random.Generator) -> np.ndarray:
        if self.cyclic:
            start = self.epoch * self.n_neg
            chosen = self.negatives.take(np.arange(start, start + self.n_neg), mode="wrap")
        else:
            chosen = rng.choice(self.negatives, size=self.n_neg, replace=False)
        order = np.concatenate([self.positives, chosen])
        if self.cyclic and (missing := -order.size % self.num_replicas):
            order = np.r_[order, rng.choice(order, size=missing, replace=missing > order.size)]
        if self.block is None:
            return rng.permutation(order)
        return _shuffle_blocks(order, self.block, rng)

    def class_weights(self) -> tuple[float, float]:
        """Weights of a positive and a negative exam that keep the loss at natural prevalence."""
        positive = self.epoch_size / (self.positives.size + self.negatives.size)
        return positive, positive * self.negatives.size / self.n_neg


def epoch_sampler(
    labels: np.ndarray, sampling: SamplingConfig, *, seed: int, block: int | None
) -> EpochSampler:
    options = {
        "seed": seed,
        "block": block,
        "num_replicas": ddp.world_size(),
        "rank": ddp.rank(),
    }
    if sampling.n_neg is None:
        return NaturalSampler(len(labels), **options)
    return DynamicPosNegSampler(labels, sampling.n_neg, cyclic=sampling.cyclic_ipw, **options)
