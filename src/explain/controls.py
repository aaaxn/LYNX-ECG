"""Controls for the explanation analyses."""

from __future__ import annotations

import numpy as np
import torch
from torch import Tensor

from models.hier_model import LynxECGModel


def random_weight_model(model: LynxECGModel, seed: int) -> LynxECGModel:
    """A copy of ``model`` with every parameter drawn again from its initialization.

    The sanity check of Adebayo et al. (2018): an explanation that looks the same
    on this model comes from the architecture or the input, not from training.
    """
    torch.manual_seed(seed)
    fresh = LynxECGModel(**model.hparams).to(next(model.parameters()).device)
    fresh.eval()
    return fresh


def contiguous_outside_nodes(
    region: Tensor, subgraph_node_batch: Tensor, generator: torch.Generator
) -> Tensor:
    """A node mask with, in each beat graph, one run of consecutive nodes outside
    ``region`` as long as the region is there, at a random start among the runs that
    fit. A beat where no run of that length fits outside the region gets its longest
    run outside the region."""
    out = torch.zeros_like(region)
    batch = subgraph_node_batch.cpu().numpy()
    inside = region.cpu().numpy()
    starts = np.flatnonzero(np.r_[True, batch[1:] != batch[:-1]])
    ends = np.r_[starts[1:], batch.size]
    for a, b in zip(starts, ends, strict=True):
        n = int(inside[a:b].sum())
        if n == 0:
            continue
        free = ~inside[a:b]
        run = np.zeros(free.size + 1, dtype=int)
        for i in range(free.size):
            run[i + 1] = run[i] + 1 if free[i] else 0
        length = min(n, int(run.max()))
        if length == 0:
            continue
        fits = np.flatnonzero(run[1:] >= length) - length + 1
        pick = int(fits[torch.randint(fits.size, (1,), generator=generator).item()])
        out[a + pick : a + pick + length] = True
    return out


def size_matched_random_nodes(
    region: Tensor, subgraph_node_batch: Tensor, generator: torch.Generator
) -> Tensor:
    """A random node mask with as many nodes in each beat graph as ``region`` has
    there, drawn uniformly from the beat's nodes."""
    keys = torch.rand(region.shape, generator=generator, device="cpu").to(region.device)
    order = torch.argsort(subgraph_node_batch.double() + keys.double())
    beat_sorted = subgraph_node_batch[order]
    counts = torch.bincount(
        subgraph_node_batch[region], minlength=int(subgraph_node_batch.max()) + 1
    )
    first = torch.searchsorted(beat_sorted, beat_sorted, right=False)
    rank = torch.arange(order.numel(), device=region.device) - first
    out = torch.zeros_like(region)
    out[order] = rank < counts[beat_sorted]
    return out


READOUT_OUTSIDE_S = 1.0e3


class ReadoutDrop:
    """Forward pre-hook on the regional readout: nodes flagged in ``drop`` leave the
    windowed pools (their R-relative time moves outside every window) and stay in
    the attention and max pools."""

    def __init__(self) -> None:
        self.drop: Tensor | None = None

    def __call__(self, _module, args):
        if self.drop is None or not bool(self.drop.any()):
            return None
        h, rpeak_t, batch, num = args
        return (
            h,
            torch.where(self.drop, torch.full_like(rpeak_t, READOUT_OUTSIDE_S), rpeak_t),
            batch,
            num,
        )
