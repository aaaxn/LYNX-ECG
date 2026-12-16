from __future__ import annotations

import itertools
import json
import math
import shutil
import time
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
import torch.nn as nn
from torch.optim.lr_scheduler import LambdaLR, ReduceLROnPlateau
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from config.train_models import OptimConfig, SubgraphRepresentationConfig
from ecg_artifact_io import staged_artifact
from training import ddp
from training.checkpoint import load_checkpoint, save_checkpoint, unwrap_model
from training.evaluate import evaluate_loader
from training.inference import bf16_autocast, forward_batch
from training.sampling import DynamicPosNegSampler

if TYPE_CHECKING:
    from models.hier_model import ModelOutput
    from training.hdf5_meta import DatasetFingerprint
    from training.splits import SplitRecord


@dataclass
class TrainResult:
    best_f1_val: float
    best_pr_auc_val: float
    epochs_completed: int
    history: list[dict[str, float]]


@dataclass
class MicroBatchStats:
    """Detached per-micro-batch scalars the epoch loop folds into its running
    training statistics.
    """

    loss: torch.Tensor
    batch_size: int


@dataclass
class EpochTotals:
    """Rank-local running sums returned by :func:`run_train_epoch`.

    ``example_count`` weights the loss means.
    """

    loss_weighted_sum: torch.Tensor
    example_count: int


class WeightAverage:
    """Exponential moving average of a model's parameters.

    The model has no buffers that training changes, so the parameters are its
    whole state.
    """

    def __init__(self, model: nn.Module, decay: float) -> None:
        self.decay = decay
        base = unwrap_model(model)
        named = [(name, p) for name, p in base.named_parameters() if p.requires_grad]
        self.param_names = [name for name, _ in named]
        self.params = [p for _, p in named]
        self.shadow = [p.detach().clone() for p in self.params]

    @torch.no_grad()
    def update(self) -> None:
        torch._foreach_lerp_(self.shadow, [p.detach() for p in self.params], 1.0 - self.decay)

    @torch.no_grad()
    def swap(self) -> None:
        """Exchange the model weights and the averaged weights. A second call undoes it."""
        model_weights = [p.detach().clone() for p in self.params]
        torch._foreach_copy_(self.params, self.shadow)
        torch._foreach_copy_(self.shadow, model_weights)

    @torch.no_grad()
    def load_shadow_from_state_dict(self, state_dict: dict[str, torch.Tensor]) -> None:
        """Populate the EMA shadow tensors from an unwrapped ``state_dict``."""
        for name, dst in zip(self.param_names, self.shadow, strict=True):
            if name not in state_dict:
                raise ValueError(f"EMA state_dict missing parameter {name!r}")
            dst.copy_(state_dict[name].to(device=dst.device, dtype=dst.dtype))

    @torch.no_grad()
    def shadow_state_dict(self, model: nn.Module) -> dict[str, torch.Tensor]:
        """Build an unwrapped ``state_dict`` using the tensors currently in ``self.shadow``.

        While :meth:`swap` is active for evaluation/checkpointing, ``self.shadow``
        holds the live training weights, so this captures ``live_model_state`` without
        mutating the active evaluation weights.
        """
        state = {k: v.detach().clone() for k, v in unwrap_model(model).state_dict().items()}
        for name, tensor in zip(self.param_names, self.shadow, strict=True):
            state[name] = tensor.detach().clone()
        return state


def cosine_with_warmup(
    optimizer: torch.optim.Optimizer, *, warmup_steps: int, total_steps: int
) -> LambdaLR:
    """Linear warmup from 1/warmup_steps of the base LR, then cosine decay to 0."""

    def factor(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = min((step - warmup_steps) / max(total_steps - warmup_steps, 1), 1.0)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return LambdaLR(optimizer, factor)


def configure_matmul_precision() -> None:
    """Enable TF32 tensor cores for float32 matmuls.

    Process-global and idempotent.
    """
    torch.set_float32_matmul_precision("high")


def build_optimizer(
    model: nn.Module, optim: OptimConfig, device: torch.device
) -> torch.optim.AdamW:
    """Construct the training AdamW exactly as the training loop uses it.

    On CUDA the fused implementation is used.
    """
    return torch.optim.AdamW(
        model.parameters(),
        lr=optim.lr,
        weight_decay=optim.weight_decay,
        fused=device.type == "cuda",
    )


def _evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    class_names: Sequence[str],
) -> tuple[dict[str, float], float, np.ndarray]:
    report = evaluate_loader(model, loader, device, class_names=class_names, thresholds="tune_f1")
    return report.metrics, report.avg_loss, report.thresholds


def _training_loss(
    train_loader: DataLoader,
) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
    sampler = getattr(train_loader, "sampler", None)
    if not (isinstance(sampler, DynamicPosNegSampler) and sampler.cyclic_ipw):
        return nn.BCEWithLogitsLoss()

    n_neg = sampler.neg_positions.size
    pos_weight = sampler.epoch_size / (sampler.pos_positions.size + n_neg)
    neg_weight = pos_weight * n_neg / sampler.n_neg

    def loss_fn(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        weights = torch.where(target.any(dim=1, keepdim=True), pos_weight, neg_weight)
        return nn.functional.binary_cross_entropy_with_logits(logits, target, weight=weights)

    return loss_fn


def run_training_step(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    batch: Any,
    device: torch.device,
    loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    grad_clip_norm: float | None,
) -> tuple[ModelOutput, torch.Tensor]:
    """Run one optimizer step on ``batch``.

    Returns ``(out, loss)``, the raw model output and the scalar training
    loss.
    """
    optimizer.zero_grad(set_to_none=True)
    with bf16_autocast(device):
        out = forward_batch(model, batch, device)
        logits = out.logits
        target = batch.y.view(logits.shape).float().to(device, non_blocking=True)
        loss = loss_fn(logits, target)
    loss.backward()
    if grad_clip_norm is not None:
        nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm, foreach=True)
    optimizer.step()
    return out, loss


def _iter_windows[T](iterable: Iterable[T], window_size: int) -> Iterator[list[T]]:
    iterator = iter(iterable)
    while window := list(itertools.islice(iterator, window_size)):
        yield window


def _normalize_gradients_(model: nn.Module, denom: int) -> None:
    for param in model.parameters():
        if param.grad is not None:
            param.grad.div_(denom)


def run_accumulated_training_step(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    window: Sequence[Any],
    device: torch.device,
    loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    grad_clip_norm: float | None,
) -> list[MicroBatchStats]:
    """Run exactly ONE optimizer step over ``window`` (one to
    ``gradient_accumulation_steps`` micro-batches) with example-weighted
    gradient accumulation.

    The accumulated gradient is the gradient of the *mean* loss over all examples
    of the window, identical to a single forward/backward on one batch of all of
    them for a mean-reduction ``loss_fn``. Gradients are zeroed once at the window
    start, clipped once, and the optimizer steps once.

    Under DDP the all-reduce is suppressed on every micro-batch except the last
    via :func:`ddp.no_sync_context`; the final micro-batch's backward reduces the
    whole accumulated gradient, which DDP averages across ranks, so with equal
    per-rank example counts the result matches the mean over the global effective
    batch. Returns one :class:`MicroBatchStats` per micro-batch.
    """
    if len(window) == 1:
        out, loss = run_training_step(model, optimizer, window[0], device, loss_fn, grad_clip_norm)
        return [
            MicroBatchStats(
                loss=loss.detach(),
                batch_size=out.logits.size(0),
            )
        ]

    optimizer.zero_grad(set_to_none=True)
    stats: list[MicroBatchStats] = []
    total_examples = 0
    last_index = len(window) - 1
    for index, batch in enumerate(window):
        with ddp.no_sync_context(model, sync=index == last_index):
            with bf16_autocast(device):
                out = forward_batch(model, batch, device)
                logits = out.logits
                target = batch.y.view(logits.shape).float().to(device, non_blocking=True)
                loss = loss_fn(logits, target)
            batch_size = logits.size(0)
            (loss * batch_size).backward()
        total_examples += batch_size
        stats.append(
            MicroBatchStats(
                loss=loss.detach(),
                batch_size=batch_size,
            )
        )
    _normalize_gradients_(model, total_examples)
    if grad_clip_norm is not None:
        nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm, foreach=True)
    optimizer.step()
    return stats


def run_train_epoch(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    train_loader: DataLoader,
    device: torch.device,
    loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    optim: OptimConfig,
    *,
    epoch: int,
    after_step: Callable[[], None] | None = None,
) -> EpochTotals:
    """Train one epoch, grouping the loader's micro-batches into windows of
    ``optim.gradient_accumulation_steps`` and taking one optimizer step per
    window (:func:`run_accumulated_training_step`). ``after_step`` runs after
    each optimizer step. Returns the rank-local running sums for the epoch summary.
    """
    running_loss = torch.zeros((), dtype=torch.float64, device=device)
    running_count = 0

    train_bar = tqdm(
        train_loader,
        desc=f"epoch {epoch}",
        leave=False,
        disable=not ddp.is_main_process(),
        total=len(train_loader) if hasattr(train_loader, "__len__") else None,
    )
    for optim_step, window in enumerate(
        _iter_windows(train_bar, optim.gradient_accumulation_steps), start=1
    ):
        stats = run_accumulated_training_step(
            model, optimizer, window, device, loss_fn, optim.grad_clip_norm
        )
        if after_step is not None:
            after_step()
        for micro in stats:
            running_loss += micro.loss.double() * micro.batch_size
            running_count += micro.batch_size
        if ddp.is_main_process() and optim_step % optim.log_every_steps == 0:
            train_bar.set_postfix(loss=f"{float(stats[-1].loss.item()):.4f}", refresh=False)

    return EpochTotals(
        loss_weighted_sum=running_loss,
        example_count=running_count,
    )


def validate_resume_optim_and_scheduler(
    resume_state: dict[str, Any],
    *,
    optim: OptimConfig,
    steps_per_epoch: int,
) -> None:
    """Validate optimizer & scheduler compatibility before modifying any run directory."""
    resume_epoch = int(resume_state["epoch"])
    if resume_epoch >= optim.epochs:
        raise ValueError(
            f"resume checkpoint epoch ({resume_epoch}) is already >= optim.epochs ({optim.epochs})"
        )

    opt_state = resume_state["optimizer_state"]
    param_groups = opt_state.get("param_groups")
    if not isinstance(param_groups, list) or not param_groups:
        raise ValueError("resume checkpoint optimizer_state has no param_groups")
    saved_wd = param_groups[0].get("weight_decay")
    if saved_wd is not None and not math.isclose(
        float(saved_wd), float(optim.weight_decay), rel_tol=1e-6, abs_tol=1e-12
    ):
        raise ValueError(
            f"resume checkpoint weight_decay={saved_wd} does not match preset "
            f"optim.weight_decay={optim.weight_decay}"
        )

    sched_state = resume_state["scheduler_state"]
    is_cosine_state = "base_lrs" in sched_state and "last_epoch" in sched_state
    is_plateau_state = "best" in sched_state and "num_bad_epochs" in sched_state
    if optim.schedule == "cosine":
        if not is_cosine_state:
            raise ValueError(
                "cannot resume a non-cosine scheduler checkpoint under optim.schedule='cosine'"
            )
        base_lrs = sched_state["base_lrs"]
        if base_lrs and not math.isclose(
            float(base_lrs[0]), float(optim.lr), rel_tol=1e-6, abs_tol=1e-12
        ):
            raise ValueError(
                f"resume checkpoint base_lr={base_lrs[0]} does not match preset optim.lr={optim.lr}"
            )
        expected_step = resume_epoch * steps_per_epoch
        saved_step = int(sched_state["last_epoch"])
        if saved_step != expected_step:
            raise ValueError(
                f"resume checkpoint cosine step count ({saved_step}) does not match "
                f"resume_epoch * steps_per_epoch ({resume_epoch} * {steps_per_epoch} = "
                f"{expected_step}); batch_size, gradient_accumulation_steps, world_size, "
                "or dataset sampling changed"
            )
    else:
        if not is_plateau_state:
            raise ValueError(
                "cannot resume a non-plateau scheduler checkpoint under optim.schedule='plateau'"
            )


def _restore_scheduler_state(
    scheduler: LambdaLR | ReduceLROnPlateau,
    optimizer: torch.optim.Optimizer,
    sched_state: dict[str, Any],
) -> None:
    """Restore scheduler state and align LR to the current schedule horizon."""
    scheduler.load_state_dict(sched_state)
    if isinstance(scheduler, LambdaLR):
        new_lrs = [
            float(base_lr * fn(scheduler.last_epoch))
            for base_lr, fn in zip(scheduler.base_lrs, scheduler.lr_lambdas, strict=True)
        ]
        for group, lr in zip(optimizer.param_groups, new_lrs, strict=True):
            group["lr"] = lr
        scheduler._last_lr = new_lrs  # type: ignore[attr-defined]


def _load_prior_history(path: Path, *, before_epoch: int) -> list[dict[str, float]]:
    if not path.exists():
        return []
    try:
        loaded = json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        raise ValueError(f"existing history file {path} is not valid JSON: {exc}") from exc
    if not isinstance(loaded, list):
        raise ValueError(f"existing history file {path} must contain a JSON list")
    out: list[dict[str, float]] = []
    for idx, entry in enumerate(loaded):
        if not isinstance(entry, dict):
            raise ValueError(f"existing history file {path} entry {idx} must be a JSON object")
        ep = entry.get("epoch")
        if isinstance(ep, bool) or not isinstance(ep, int) or ep < 1:
            raise ValueError(
                f"existing history file {path} entry {idx} has invalid 'epoch': {ep!r}"
            )
        if ep < before_epoch:
            row: dict[str, float] = {}
            for k, v in entry.items():
                if not isinstance(k, str) or isinstance(v, bool) or not isinstance(v, (int, float)):
                    raise ValueError(
                        f"existing history file {path} entry {idx} has non-numeric field {k!r}"
                    )
                row[k] = float(v) if not isinstance(v, int) else v
            out.append(row)
    return out


def _reset_adam_first_moment(optimizer: torch.optim.Optimizer) -> None:
    """Zero AdamW first moment (``exp_avg``) while keeping ``exp_avg_sq`` and ``step``."""
    for state in optimizer.state.values():
        if isinstance(state, dict) and "exp_avg" in state and torch.is_tensor(state["exp_avg"]):
            state["exp_avg"].zero_()


def _finite_metric(metrics: Any, key: str) -> float:
    if not isinstance(metrics, dict):
        return -1.0
    value = metrics.get(key)
    if isinstance(value, (int, float)) and np.isfinite(value):
        return float(value)
    return -1.0


def _sync_best_checkpoint(dest: Path, src: Path) -> None:
    with staged_artifact(dest, overwrite=True) as staged:
        shutil.copy2(src, staged)


def train(
    *,
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    optim: OptimConfig,
    class_names: Sequence[str],
    dataset_fingerprint: DatasetFingerprint,
    device: torch.device,
    ckpt_dir: Path,
    subgraph_representation: SubgraphRepresentationConfig,
    split_record: SplitRecord,
    symmetrize_edges: bool = False,
    resume_state: dict[str, Any] | None = None,
    resume_path: Path | None = None,
    allow_ema_warm_resume: bool = False,
) -> TrainResult:
    """Run the full (or resumed) training schedule.

    Returns the run history (per-eval metric dicts) and best val metrics.
    Both checkpoints (``best_f1_val.pt``, ``best_pr_auc_val.pt``) are written
    by rank 0 only when their respective metric improves. Training uses mean
    BCE, weighted by inverse inclusion probability only for cyclic sampling.
    """
    torch.manual_seed(optim.seed)
    np.random.seed(optim.seed)

    configure_matmul_precision()

    steps_per_epoch = math.ceil(len(train_loader) / optim.gradient_accumulation_steps)
    optimizer = build_optimizer(model, optim, device)
    scheduler: LambdaLR | ReduceLROnPlateau
    if optim.schedule == "cosine":
        scheduler = cosine_with_warmup(
            optimizer,
            warmup_steps=max(round(optim.warmup_epochs * steps_per_epoch), 1),
            total_steps=optim.epochs * steps_per_epoch,
        )
    else:
        scheduler = ReduceLROnPlateau(
            optimizer, mode="max", factor=optim.scheduler_factor, patience=optim.scheduler_patience
        )
    average = WeightAverage(model, optim.ema_decay) if optim.ema_decay is not None else None

    history: list[dict[str, float]] = []
    best_f1 = -1.0
    best_pr_auc = -1.0
    start_epoch = 1

    if resume_state is not None:
        validate_resume_optim_and_scheduler(
            resume_state,
            optim=optim,
            steps_per_epoch=steps_per_epoch,
        )
        start_epoch = int(resume_state["epoch"]) + 1
        optimizer.load_state_dict(resume_state["optimizer_state"])
        _restore_scheduler_state(scheduler, optimizer, resume_state["scheduler_state"])

        if average is not None:
            if "live_model_state" in resume_state:
                average.load_shadow_from_state_dict(resume_state["model_state"])
            elif allow_ema_warm_resume:
                _reset_adam_first_moment(optimizer)
            else:
                raise ValueError(
                    "resume checkpoint has no 'live_model_state' for EMA run; pass "
                    "allow_ema_warm_resume=True (--resume-from-ema) for warm continuation"
                )

        resume_metrics = resume_state.get("metrics")
        resume_f1 = _finite_metric(resume_metrics, "f1/macro")
        resume_pr_auc = _finite_metric(resume_metrics, "pr_auc/macro")
        best_f1 = max(best_f1, resume_f1)
        best_pr_auc = max(best_pr_auc, resume_pr_auc)

        sync_targets: list[Path] = []
        for fname, key, resume_val in (
            ("best_f1_val.pt", "f1/macro", resume_f1),
            ("best_pr_auc_val.pt", "pr_auc/macro", resume_pr_auc),
        ):
            existing = ckpt_dir / fname
            if existing.exists():
                existing_state = load_checkpoint(existing)
                existing_epoch = int(existing_state.get("epoch", 0))
                if existing_epoch > start_epoch - 1:
                    raise ValueError(
                        f"existing {existing} is from future epoch {existing_epoch} > "
                        f"resume epoch {start_epoch - 1}"
                    )
                val = _finite_metric(existing_state.get("metrics"), key)
                if key == "f1/macro":
                    best_f1 = max(best_f1, val)
                else:
                    best_pr_auc = max(best_pr_auc, val)
                if (
                    resume_path is not None
                    and resume_val > val
                    and existing.resolve() != resume_path.resolve()
                ):
                    sync_targets.append(existing)
            elif resume_path is not None:
                sync_targets.append(existing)

        if sync_targets:
            ddp.barrier()
            if ddp.is_main_process():
                assert resume_path is not None
                for target in sync_targets:
                    _sync_best_checkpoint(target, resume_path)
            ddp.barrier()

        history = _load_prior_history(ckpt_dir / "history.json", before_epoch=start_epoch)

    def after_step() -> None:
        if isinstance(scheduler, LambdaLR):
            scheduler.step()
        if average is not None:
            average.update()

    loss_fn = _training_loss(train_loader)

    patience_left = optim.early_stop_patience
    if (
        resume_state is not None
        and history
        and int(history[-1].get("epoch", -1)) == start_epoch - 1
        and "patience_left" in history[-1]
    ):
        patience_left = min(
            optim.early_stop_patience,
            max(0, int(history[-1]["patience_left"])),
        )
    epochs_completed = start_epoch - 1

    epoch_iter = tqdm(
        range(start_epoch, optim.epochs + 1),
        desc="epochs",
        disable=not ddp.is_main_process(),
        initial=start_epoch - 1,
        total=optim.epochs,
    )
    for epoch in epoch_iter:
        epochs_completed = epoch
        model.train()
        if hasattr(train_loader, "sampler") and hasattr(train_loader.sampler, "set_epoch"):
            train_loader.sampler.set_epoch(epoch)

        epoch_start = time.time()
        totals = run_train_epoch(
            model,
            optimizer,
            train_loader,
            device,
            loss_fn,
            optim,
            epoch=epoch,
            after_step=after_step,
        )
        train_totals = torch.stack(
            [
                totals.loss_weighted_sum,
                torch.tensor(float(totals.example_count), dtype=torch.float64, device=device),
            ]
        )
        ddp.all_reduce_sum(train_totals)
        r_loss, r_count = train_totals
        train_loss = float(r_loss.item() / max(r_count.item(), 1.0))
        epoch_time = time.time() - epoch_start

        base_metrics = {
            "train/loss_epoch": train_loss,
            "epoch": epoch,
            "epoch_time_s": epoch_time,
            "lr": float(optimizer.param_groups[0]["lr"]),
        }

        do_eval = (epoch % max(1, optim.eval_val_every_epochs)) == 0
        if not do_eval:
            continue

        if average is not None:
            average.swap()
        val_metrics, val_loss, val_thresholds = _evaluate(
            model,
            val_loader,
            device,
            class_names,
        )
        f1_macro = val_metrics.get("f1/macro", float("nan"))
        auroc_macro = val_metrics.get("auroc/macro", float("nan"))
        pr_auc_macro = val_metrics.get("pr_auc/macro", float("nan"))

        improved_f1 = np.isfinite(f1_macro) and f1_macro > best_f1
        improved_pr_auc = np.isfinite(pr_auc_macro) and pr_auc_macro > best_pr_auc

        if improved_f1:
            best_f1 = float(f1_macro)
            patience_left = optim.early_stop_patience
        else:
            patience_left -= 1
        if improved_pr_auc:
            best_pr_auc = float(pr_auc_macro)

        if isinstance(scheduler, ReduceLROnPlateau):
            scheduler.step(f1_macro if np.isfinite(f1_macro) else 0.0)

        live_state = (
            average.shadow_state_dict(model)
            if average is not None and (improved_f1 or improved_pr_auc) and ddp.is_main_process()
            else None
        )

        if ddp.is_main_process():
            if improved_f1:
                parts = [
                    f"f1={best_f1:.4f}",
                    f"pr_auc={pr_auc_macro:.4f}" if np.isfinite(pr_auc_macro) else "pr_auc=nan",
                    f"auroc={auroc_macro:.4f}" if np.isfinite(auroc_macro) else "auroc=nan",
                    f"val_loss={val_loss:.4f}",
                ]
                tqdm.write(f"best f1 val - epoch {epoch}: {', '.join(parts)}")
            for improved, filename in (
                (improved_f1, "best_f1_val.pt"),
                (improved_pr_auc, "best_pr_auc_val.pt"),
            ):
                if not improved:
                    continue
                save_checkpoint(
                    ckpt_dir / filename,
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    epoch=epoch,
                    metric_dict=val_metrics,
                    thresholds=val_thresholds,
                    class_names=class_names,
                    dataset_fingerprint=dataset_fingerprint,
                    symmetrize_edges=symmetrize_edges,
                    subgraph_representation=subgraph_representation,
                    split_record=split_record,
                    live_model_state=live_state,
                )
            log_payload = {
                **base_metrics,
                "val/loss": val_loss,
                "patience_left": patience_left,
            }
            log_payload.update({f"val/{k}": v for k, v in val_metrics.items()})
            log_payload.update(
                {
                    f"val/threshold/{cls}": float(val_thresholds[i])
                    for i, cls in enumerate(class_names)
                }
            )
            history.append(log_payload)
            tqdm.write(f"[epoch-metrics] {json.dumps(log_payload)}")
        if average is not None:
            average.swap()

        postfix = {
            "train_loss": f"{train_loss:.4f}",
            "val_loss": f"{val_loss:.4f}",
            "f1": f"{f1_macro:.4f}" if np.isfinite(f1_macro) else "nan",
            "pr_auc": f"{pr_auc_macro:.4f}" if np.isfinite(pr_auc_macro) else "nan",
            "patience": patience_left,
        }
        epoch_iter.set_postfix(refresh=False, **postfix)

        if patience_left <= 0:
            if ddp.is_main_process():
                tqdm.write(
                    f"[train] early stop at epoch {epoch}; "
                    f"best f1/macro={best_f1:.4f}, best pr_auc/macro={best_pr_auc:.4f}"
                )
            break

    return TrainResult(
        best_f1_val=float(best_f1),
        best_pr_auc_val=float(best_pr_auc),
        epochs_completed=epochs_completed,
        history=history,
    )


def write_history_json(history: list[dict[str, float]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        json.dump(history, f, indent=2)
