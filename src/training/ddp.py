from __future__ import annotations

import os
from contextlib import AbstractContextManager, nullcontext
from datetime import timedelta

import torch
import torch.distributed as dist


def is_distributed() -> bool:
    return dist.is_available() and dist.is_initialized()


def world_size() -> int:
    return dist.get_world_size() if is_distributed() else 1


def rank() -> int:
    return dist.get_rank() if is_distributed() else 0


def is_main_process() -> bool:
    return rank() == 0


def init_distributed(backend: str | None = None) -> bool:
    """Initialize the default process group from torchrun env vars."""
    if "RANK" not in os.environ or "WORLD_SIZE" not in os.environ:
        return False
    if dist.is_available() and dist.is_initialized():
        return True
    if backend is None:
        backend = "nccl" if torch.cuda.is_available() else "gloo"
    dist.init_process_group(backend=backend, timeout=timedelta(minutes=10))
    if torch.cuda.is_available():
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        torch.cuda.set_device(local_rank)
    return True


def shutdown_distributed() -> None:
    if is_distributed():
        dist.destroy_process_group()


def wrap_model(
    model: torch.nn.Module,
    *,
    find_unused_parameters: bool = False,
) -> torch.nn.Module:
    """Wrap ``model`` in DDP on the current CUDA device; no-op single-process.

    Keep ``static_graph=False``: ``ModelOutput`` is an opaque pytree leaf, so a
    static DDP reducer skips its first all-reduce hook and leaves ranks unsynced.
    """
    if not is_distributed():
        return model
    local_rank = int(torch.cuda.current_device()) if torch.cuda.is_available() else None
    return torch.nn.parallel.DistributedDataParallel(
        model,
        device_ids=[local_rank] if local_rank is not None else None,
        find_unused_parameters=find_unused_parameters,
        gradient_as_bucket_view=True,
        static_graph=False,
    )


def wrap_and_compile_model(
    base_model: torch.nn.Module,
    *,
    find_unused_parameters: bool = False,
    use_compile: bool,
) -> torch.nn.Module:
    """Wrap ``base_model`` in DDP, then optionally ``torch.compile`` outside DDP so DDPOptimizer overlaps all-reduce."""
    model = wrap_model(base_model, find_unused_parameters=find_unused_parameters)
    if use_compile:
        model = torch.compile(model, dynamic=True)
    return model


def find_ddp_module(
    model: torch.nn.Module,
) -> torch.nn.parallel.DistributedDataParallel | None:
    """Return the underlying :class:`DistributedDataParallel` wrapper, if any."""
    if isinstance(model, torch.nn.parallel.DistributedDataParallel):
        return model
    orig = getattr(model, "_orig_mod", None)
    if isinstance(orig, torch.nn.parallel.DistributedDataParallel):
        return orig
    return None


def no_sync_context(model: torch.nn.Module, *, sync: bool) -> AbstractContextManager[None]:
    """Select whether a micro-batch backward synchronizes gradients across DDP ranks."""
    if sync:
        return nullcontext()
    ddp_module = find_ddp_module(model)
    if ddp_module is None:
        return nullcontext()
    return ddp_module.no_sync()


def barrier() -> None:
    """Block until all ranks reach this point; no-op when single-process."""
    if is_distributed():
        device_id = torch.cuda.current_device() if torch.cuda.is_available() else None
        dist.barrier(device_ids=[device_id] if device_id is not None else None)


def all_gather_concat(tensor: torch.Tensor) -> torch.Tensor:
    """Gather a tensor across ranks and concatenate along dim 0."""
    if not is_distributed():
        return tensor.detach().cpu()

    ws = world_size()
    sizes = torch.zeros(ws, dtype=torch.long, device=tensor.device)
    sizes[rank()] = tensor.size(0)
    dist.all_reduce(sizes, op=dist.ReduceOp.SUM)
    max_size = int(sizes.max().item())

    pad = max_size - tensor.size(0)
    if pad > 0:
        padding_shape = (pad, *tensor.shape[1:])
        tensor = torch.cat([tensor, tensor.new_zeros(padding_shape)], dim=0)

    gathered = [torch.empty_like(tensor) for _ in range(ws)]
    dist.all_gather(gathered, tensor)

    chunks: list[torch.Tensor] = []
    for r in range(ws):
        n = int(sizes[r].item())
        chunks.append(gathered[r][:n])
    return torch.cat(chunks, dim=0).detach().cpu()


def all_reduce_sum(tensor: torch.Tensor) -> torch.Tensor:
    if is_distributed():
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    return tensor
