"""Benchmark the LYNX v3 training stack: loader, step, e2e, eval, parity."""

from __future__ import annotations

import argparse
import itertools
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from config.train_models import TrainPreset, load_train_preset
from training.hdf5_meta import read_hdf5_meta
from training.inference import batch_to_forward_kwargs, bf16_autocast, forward_batch
from training.loaders import build_datasets, build_loaders_from_datasets
from training.splits import resolve_splits
from training.train import (
    _training_loss,
    build_optimizer,
    configure_matmul_precision,
    run_training_step,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--batch-sizes", default="32")
    p.add_argument("--eval-batch-sizes", default="32,128,256,512")
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--steps", type=int, default=60)
    p.add_argument("--e2e-steps", type=int, default=100)
    p.add_argument("--loader-batches", type=int, default=300)
    p.add_argument("--eval-batches", type=int, default=40)
    p.add_argument("--sections", default="loader,step,e2e,eval")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--num-workers", type=int, default=None)
    p.add_argument("--out", type=Path, required=True)
    return p.parse_args(argv)


def _git_sha() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            cwd=REPO_ROOT,
        ).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "<unknown>"


def _meminfo_cached_gb() -> float:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("Cached:"):
                return float(line.split()[1]) / 1024**2
    except OSError:
        pass
    return float("nan")


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _reset_peak(device: torch.device) -> None:
    _sync(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def _peak_mem_gb(device: torch.device) -> dict[str, float]:
    if device.type != "cuda":
        return {}
    return {
        "peak_alloc_gb": torch.cuda.max_memory_allocated(device) / 1024**3,
        "peak_reserved_gb": torch.cuda.max_memory_reserved(device) / 1024**3,
    }


def _fetch_pool(loader: DataLoader, pool_size: int) -> list[Any]:
    pool = list(itertools.islice(iter(loader), pool_size))
    if len(pool) < pool_size:
        raise RuntimeError(f"loader yielded only {len(pool)} batches; need {pool_size}")
    return pool


class _BenchEnv:
    def __init__(self, preset: TrainPreset, meta: Any, device: torch.device, num_workers: int):
        self.preset, self.meta, self.device, self.num_workers = preset, meta, device, num_workers
        splits = resolve_splits(preset, meta)
        self.datasets = build_datasets(
            dataset_path=Path(preset.dataset_path),
            test_dataset_path=Path(preset.test_dataset_path)
            if preset.test_dataset_path is not None
            else None,
            num_leads=meta.num_leads,
            train_idx=splits.train_idx,
            val_idx=splits.val_idx,
            test_idx=splits.test_idx,
            subgraph_representation=preset.subgraph_representation,
            augment=preset.augment,
        )

    def _loaders(self, batch_size: int) -> tuple[DataLoader, DataLoader, DataLoader]:
        return build_loaders_from_datasets(
            train_ds=self.datasets[0],
            val_ds=self.datasets[1],
            test_ds=self.datasets[2],
            batch_size=batch_size,
            eval_batch_size=batch_size,
            num_workers=self.num_workers,
            distributed=False,
            seed=self.preset.optim.seed,
            device=self.device,
            shuffle_block_exams=self.preset.optim.shuffle_block_exams,
            sampling=self.preset.sampling,
        )

    def train_loader(self, batch_size: int, epoch: int) -> DataLoader:
        loader = self._loaders(batch_size)[0]
        if hasattr(loader, "sampler") and hasattr(loader.sampler, "set_epoch"):
            loader.sampler.set_epoch(epoch)
        return loader

    def val_loader(self, batch_size: int) -> DataLoader:
        return self._loaders(batch_size)[1]

    def build_model(self, compile_model: bool = False) -> nn.Module:
        torch.manual_seed(self.preset.optim.seed)
        model: nn.Module = self.preset.model.build(
            num_classes=self.meta.num_classes, num_leads=self.meta.num_leads
        ).to(self.device)
        return torch.compile(model, dynamic=True) if compile_model else model


def bench_loader(env: _BenchEnv, batch_size: int, n_batches: int) -> dict[str, Any]:
    if n_batches < 1:
        raise ValueError(f"n_batches must be >= 1, got {n_batches}")
    cached_before = _meminfo_cached_gb()
    t0 = time.perf_counter()
    it = iter(env.train_loader(batch_size, epoch=0))
    first = next(it)
    t_first = time.perf_counter() - t0
    first_exams, first_nodes = int(first.num_graphs), int(first.x.size(0))
    batches, exams, nodes = 1, first_exams, first_nodes
    for batch in itertools.islice(it, max(0, n_batches - 1)):
        batches += 1
        exams, nodes = exams + int(batch.num_graphs), nodes + int(batch.x.size(0))
    elapsed = time.perf_counter() - t0
    steady_elapsed = elapsed - t_first
    if batches > 1 and steady_elapsed > 0:
        rate_exams = (exams - first_exams) / steady_elapsed
        rate_nodes = (nodes - first_nodes) / steady_elapsed
    else:
        rate_exams = exams / elapsed if elapsed > 0 else 0.0
        rate_nodes = nodes / elapsed if elapsed > 0 else 0.0
    return {
        "batch_size": batch_size,
        "batches": batches,
        "exams": exams,
        "time_to_first_batch_s": t_first,
        "elapsed_s": elapsed,
        "steady_elapsed_s": steady_elapsed,
        "exams_per_s": rate_exams,
        "nodes_per_s": rate_nodes,
        "page_cached_gb_before": cached_before,
        "page_cached_gb_after": _meminfo_cached_gb(),
    }


def bench_train(
    env: _BenchEnv,
    batch_size: int,
    warmup: int,
    steps: int,
    use_compile: bool,
    *,
    e2e: bool,
    pool_size: int = 8,
) -> dict[str, Any]:
    loader = env.train_loader(batch_size, epoch=2 if e2e else 1)
    loss_fn = _training_loss(loader)
    model = env.build_model(use_compile).train()
    opt = build_optimizer(model, env.preset.optim, env.device)
    clip = env.preset.optim.grad_clip_norm
    stream = iter(loader) if e2e else itertools.cycle(_fetch_pool(loader, pool_size))
    for batch in itertools.islice(stream, warmup):
        run_training_step(model, opt, batch, env.device, loss_fn, clip)
    _reset_peak(env.device)
    exams, completed, data_wait_s, t0 = 0, 0, 0.0, time.perf_counter()
    for _ in range(steps):
        tf = time.perf_counter()
        if (batch := next(stream, None)) is None:
            break
        data_wait_s += time.perf_counter() - tf
        exams += int(batch.num_graphs)
        completed += 1
        run_training_step(model, opt, batch, env.device, loss_fn, clip)
    _sync(env.device)
    elapsed = time.perf_counter() - t0
    if completed == 0:
        raise RuntimeError("loader yielded 0 timed batches")
    out: dict[str, Any] = {
        "batch_size": batch_size,
        "steps": completed,
        "exams": exams,
        "ms_per_step": elapsed / completed * 1e3,
        "exams_per_s": exams / elapsed,
        **_peak_mem_gb(env.device),
    }
    if e2e:
        out["data_wait_frac"] = data_wait_s / elapsed
    return out


def bench_eval(env: _BenchEnv, batch_size: int, n_batches: int) -> dict[str, Any]:
    if n_batches < 1:
        raise ValueError(f"n_batches must be >= 1, got {n_batches}")
    model = env.build_model().eval()
    exams = 0
    with torch.inference_mode():
        it = iter(env.val_loader(batch_size))
        for batch in itertools.islice(it, 3):
            with bf16_autocast(env.device):
                forward_batch(model, batch, env.device)
        _reset_peak(env.device)
        batches = 0
        t0 = time.perf_counter()
        for batch in itertools.islice(it, n_batches):
            with bf16_autocast(env.device):
                forward_batch(model, batch, env.device)
            batches += 1
            exams += int(batch.num_graphs)
        _sync(env.device)
        elapsed = time.perf_counter() - t0
    return {
        "batch_size": batch_size,
        "batches": batches,
        "exams": exams,
        "exams_per_s": exams / elapsed if elapsed > 0 else 0.0,
        **_peak_mem_gb(env.device),
    }


def bench_parity(env: _BenchEnv, n_batches: int = 4) -> dict[str, Any]:
    eager = env.build_model().eval()
    comp_base = env.build_model()
    comp_base.load_state_dict(eager.state_dict())
    compiled = torch.compile(comp_base, dynamic=True).eval()
    max_fp32 = max_bf16 = 0.0
    with torch.inference_mode():
        for batch in _fetch_pool(env.val_loader(32), n_batches):
            kw = batch_to_forward_kwargs(batch.to(env.device))
            max_fp32 = max(
                max_fp32, (eager(**kw).logits - compiled(**kw).logits).abs().max().item()
            )
            with bf16_autocast(env.device):
                max_bf16 = max(
                    max_bf16, (eager(**kw).logits - compiled(**kw).logits).abs().max().item()
                )
    return {
        "batches": n_batches,
        "max_abs_logit_diff_fp32": max_fp32,
        "max_abs_logit_diff_bf16_autocast": max_bf16,
    }


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    sections = [s.strip() for s in args.sections.split(",") if s.strip()]
    if args.compile and "parity" not in sections:
        sections.append("parity")
    known = {"loader", "step", "e2e", "eval", "parity"}
    if set(sections) - known:
        raise SystemExit(
            f"unknown sections: {sorted(set(sections) - known)}; valid: {sorted(known)}"
        )
    if "parity" in sections and not args.compile:
        raise SystemExit("the parity section requires --compile")

    if "eval" in sections and args.eval_batches < 1:
        raise SystemExit(f"--eval-batches must be >= 1, got {args.eval_batches}")
    if "loader" in sections and args.loader_batches < 1:
        raise SystemExit(f"--loader-batches must be >= 1, got {args.loader_batches}")
    preset = load_train_preset(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    configure_matmul_precision()
    num_workers = args.num_workers if args.num_workers is not None else preset.optim.num_workers
    t0 = time.perf_counter()
    env = _BenchEnv(preset, read_hdf5_meta(Path(preset.dataset_path)), device, num_workers)
    env_info: dict[str, Any] = {
        "torch": torch.__version__,
        "git_sha": _git_sha(),
        "device": str(device),
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
    }
    if device.type == "cuda":
        env_info["gpu"], env_info["cuda"] = torch.cuda.get_device_name(device), torch.version.cuda
    results: dict[str, Any] = {
        "config": str(args.config),
        "dataset_path": preset.dataset_path,
        "num_workers": num_workers,
        "compile": bool(args.compile),
        "env": env_info,
        "dataset_startup_s": time.perf_counter() - t0,
        "sections": {},
    }

    def oom_guard(fn, *fn_args, **fn_kw) -> dict[str, Any]:
        try:
            return fn(*fn_args, **fn_kw)
        except torch.cuda.OutOfMemoryError as exc:
            torch.cuda.empty_cache()
            return {"error": "cuda_oom", "detail": str(exc).split("\n")[0]}

    def sweep(sizes: list[int], fn, *extra, **kw) -> list[dict[str, Any]]:
        return [{**oom_guard(fn, env, bs, *extra, **kw), "batch_size": bs} for bs in sizes]

    bs_list = [int(b) for b in args.batch_sizes.split(",")]
    eval_bs_list = [int(b) for b in args.eval_batch_sizes.split(",")]
    runners = {
        "loader": lambda: bench_loader(env, preset.optim.batch_size, args.loader_batches),
        "step": lambda: sweep(
            bs_list, bench_train, args.warmup, args.steps, args.compile, e2e=False
        ),
        "e2e": lambda: sweep(
            bs_list, bench_train, args.warmup, args.e2e_steps, args.compile, e2e=True
        ),
        "eval": lambda: sweep(eval_bs_list, bench_eval, args.eval_batches),
        "parity": lambda: bench_parity(env),
    }
    for name in sections:
        results["sections"][name] = runners[name]()
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=2))
    print(f"[bench] wrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
