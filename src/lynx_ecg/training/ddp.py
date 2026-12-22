"""Distributed training over torchrun. Every function also works in a single process."""

from __future__ import annotations

import os
from contextlib import AbstractContextManager, nullcontext
from datetime import timedelta

import torch
import torch.distributed as dist
from torch import Tensor, nn
from torch.nn.parallel import DistributedDataParallel


def world_size() -> int:
    return dist.get_world_size() if dist.is_initialized() else 1


def rank() -> int:
    return dist.get_rank() if dist.is_initialized() else 0


def is_main_process() -> bool:
    return rank() == 0


def init_distributed() -> None:
    """Join the processes that torchrun started."""
    cuda = torch.cuda.is_available()
    dist.init_process_group("nccl" if cuda else "gloo", timeout=timedelta(minutes=10))
    if cuda:
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))


def shutdown_distributed() -> None:
    if dist.is_initialized():
        dist.destroy_process_group()


def wrap_and_compile(model: nn.Module, *, compile_model: bool) -> nn.Module:
    """Compile outside DDP, so that DDP can overlap its communication with the backward pass.

    Keep ``static_graph=False``: DDP cannot look into ``ModelOutput``, and a static reducer
    would skip its first all-reduce and leave the ranks different.
    """
    if dist.is_initialized():
        devices = [torch.cuda.current_device()] if torch.cuda.is_available() else None
        model = DistributedDataParallel(
            model, device_ids=devices, gradient_as_bucket_view=True, static_graph=False
        )
    return torch.compile(model, dynamic=True) if compile_model else model


def unwrap(model: nn.Module) -> nn.Module:
    model = getattr(model, "_orig_mod", model)
    return model.module if isinstance(model, DistributedDataParallel) else model


def no_sync(model: nn.Module) -> AbstractContextManager[None]:
    """Skip the gradient exchange of one backward pass."""
    model = getattr(model, "_orig_mod", model)
    return model.no_sync() if isinstance(model, DistributedDataParallel) else nullcontext()


def barrier() -> None:
    if dist.is_initialized():
        cuda = torch.cuda.is_available()
        dist.barrier(device_ids=[torch.cuda.current_device()] if cuda else None)


def sum_over_ranks(value: Tensor) -> Tensor:
    if dist.is_initialized():
        dist.all_reduce(value)
    return value


def gather_rows(rows: Tensor) -> Tensor:
    """Concatenate on the CPU the rows of every rank, which may differ in number."""
    if not dist.is_initialized():
        return rows.cpu()
    counts = torch.zeros(world_size(), dtype=torch.long, device=rows.device)
    counts[rank()] = len(rows)
    dist.all_reduce(counts)
    padded = rows.new_zeros((int(counts.max()), *rows.shape[1:]))
    padded[: len(rows)] = rows
    gathered = [torch.empty_like(padded) for _ in counts]
    dist.all_gather(gathered, padded)
    return torch.cat([part[:n] for part, n in zip(gathered, counts, strict=True)]).cpu()
