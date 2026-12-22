"""The training loop: optimizer steps, validation, best checkpoints, resuming."""

from __future__ import annotations

import itertools
import json
import math
import shutil
import time
from collections.abc import Callable, Sequence
from contextlib import nullcontext
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn.functional import binary_cross_entropy_with_logits
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR, ReduceLROnPlateau
from torch.utils.data import DataLoader
from tqdm import tqdm

from lynx_ecg.config.training import OptimConfig
from lynx_ecg.evaluation.predict import Report, autocast, evaluate
from lynx_ecg.files import staged_artifact, write_json_atomic
from lynx_ecg.training import ddp
from lynx_ecg.training.batch import ExamBatch
from lynx_ecg.training.checkpoint import Checkpoint, TrainingData, save_checkpoint
from lynx_ecg.training.sampling import DynamicPosNegSampler, EpochSampler

LossFunction = Callable[[Tensor, Tensor], Tensor]
BEST_CHECKPOINTS = {"f1/macro": "best_f1_val.pt", "pr_auc/macro": "best_pr_auc_val.pt"}


class WeightAverage:
    """Exponential moving average of the trained parameters."""

    def __init__(self, model: nn.Module, decay: float) -> None:
        self.decay = decay
        self.model = ddp.unwrap(model)
        self.names, self.params = zip(*self.model.named_parameters(), strict=True)
        self.average = [param.detach().clone() for param in self.params]

    @torch.no_grad()
    def update(self) -> None:
        torch._foreach_lerp_(self.average, self.params, 1.0 - self.decay)

    @torch.no_grad()
    def swap(self) -> None:
        """Exchange the weights of the model and the average. A second call undoes it."""
        weights = [param.clone() for param in self.params]
        torch._foreach_copy_(self.params, self.average)
        torch._foreach_copy_(self.average, weights)

    @torch.no_grad()
    def load(self, state: dict[str, Tensor]) -> None:
        for name, average in zip(self.names, self.average, strict=True):
            average.copy_(state[name])

    def state_dict(self) -> dict[str, Tensor]:
        """The state of the model with the weights that are now in the average."""
        return self.model.state_dict() | dict(zip(self.names, self.average, strict=True))


def steps_per_epoch(loader: DataLoader, optim: OptimConfig) -> int:
    return math.ceil(len(loader) / optim.gradient_accumulation_steps)


def build_optimizer(model: nn.Module, optim: OptimConfig, device: torch.device) -> AdamW:
    return AdamW(
        model.parameters(),
        lr=optim.lr,
        weight_decay=optim.weight_decay,
        fused=device.type == "cuda",
    )


def build_scheduler(
    optimizer: AdamW, optim: OptimConfig, epoch_steps: int
) -> LambdaLR | ReduceLROnPlateau:
    """Linear warmup and cosine decay to 0 at every step, or a cut when validation F1 stalls."""
    if optim.schedule == "plateau":
        return ReduceLROnPlateau(
            optimizer, mode="max", factor=optim.scheduler_factor, patience=optim.scheduler_patience
        )
    warmup = max(round(optim.warmup_epochs * epoch_steps), 1)
    decay = max(optim.epochs * epoch_steps - warmup, 1)

    def factor(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        return 0.5 * (1.0 + math.cos(math.pi * min((step - warmup) / decay, 1.0)))

    return LambdaLR(optimizer, factor)


def training_loss(sampler: EpochSampler) -> LossFunction:
    """Binary cross-entropy, weighted per exam when the epochs cycle over the negatives."""
    if not (isinstance(sampler, DynamicPosNegSampler) and sampler.cyclic):
        return binary_cross_entropy_with_logits
    positive, negative = sampler.class_weights()

    def loss(logits: Tensor, target: Tensor) -> Tensor:
        weight = torch.where(target.any(dim=1, keepdim=True), positive, negative)
        return binary_cross_entropy_with_logits(logits, target, weight=weight)

    return loss


def training_step(
    model: nn.Module,
    optimizer: AdamW,
    batches: Sequence[ExamBatch],
    device: torch.device,
    loss_function: LossFunction,
    grad_clip_norm: float | None,
) -> tuple[Tensor, int]:
    """One optimizer step on all the batches. Returns the summed loss and the number of exams."""
    optimizer.zero_grad(set_to_none=True)
    num_exams = sum(batch.num_exams for batch in batches)
    total = torch.zeros((), dtype=torch.float64, device=device)
    for i, batch in enumerate(batches, start=1):
        with nullcontext() if i == len(batches) else ddp.no_sync(model):
            target = batch.y.to(device, non_blocking=True)
            with autocast(device):
                loss = loss_function(model(**batch.model_inputs(device)).logits, target)
            (loss * (batch.num_exams / num_exams)).backward()
        total += loss.detach().double() * batch.num_exams
    if grad_clip_norm is not None:
        nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm, foreach=True)
    optimizer.step()
    return total, num_exams


def require_resumable(
    checkpoint: Checkpoint, optim: OptimConfig, epoch_steps: int, *, from_ema: bool
) -> None:
    """Fail if training with these options cannot continue from the checkpoint."""
    if checkpoint.epoch >= optim.epochs:
        raise ValueError(
            f"{checkpoint.path} is at epoch {checkpoint.epoch}, so --epochs must be higher "
            f"than that, got {optim.epochs}"
        )
    if optim.ema_decay is not None and "live_model_state" not in checkpoint.state and not from_ema:
        raise ValueError(
            f"{checkpoint.path} has only averaged weights; pass --resume-from-ema to start from them"
        )
    if missing := {"optimizer_state", "scheduler_state"} - set(checkpoint.state):
        raise ValueError(f"{checkpoint.path} cannot resume training without {sorted(missing)}")
    scheduler = checkpoint.state["scheduler_state"]
    expected = {"weight_decay": optim.weight_decay, "schedule": optim.schedule}
    saved = {
        "weight_decay": checkpoint.state["optimizer_state"]["param_groups"][0]["weight_decay"],
        "schedule": "cosine" if "base_lrs" in scheduler else "plateau",
    }
    if saved["schedule"] == optim.schedule == "cosine":
        expected |= {"lr": optim.lr, "steps": checkpoint.epoch * epoch_steps}
        saved |= {"lr": scheduler["base_lrs"][0], "steps": scheduler["last_epoch"]}
    if saved != expected:
        raise ValueError(f"{checkpoint.path} was trained with {saved}, not {expected}")


def _restore_optimization(
    checkpoint: Checkpoint,
    optimizer: AdamW,
    scheduler: LambdaLR | ReduceLROnPlateau,
    average: WeightAverage | None,
) -> None:
    optimizer.load_state_dict(checkpoint.state["optimizer_state"])
    scheduler.load_state_dict(checkpoint.state["scheduler_state"])
    if isinstance(scheduler, LambdaLR):
        # The saved rate follows the old number of epochs.
        for group, base, factor in zip(
            optimizer.param_groups, scheduler.base_lrs, scheduler.lr_lambdas, strict=True
        ):
            group["lr"] = base * factor(scheduler.last_epoch)
    if average is None:
        return
    if "live_model_state" in checkpoint.state:
        average.load(checkpoint.state["model_state"])
    else:
        for state in optimizer.state.values():
            state["exp_avg"].zero_()


def _restore_best(checkpoint: Checkpoint, run_dir: Path) -> dict[str, float]:
    """Keep the better of the resumed checkpoint and the best ones already in the run folder."""
    best, replaced = {}, []
    for metric, name in BEST_CHECKPOINTS.items():
        path = run_dir / name
        best[metric] = Checkpoint.load(path).metric(metric) if path.exists() else -math.inf
        if checkpoint.metric(metric) > best[metric]:
            best[metric] = checkpoint.metric(metric)
            replaced.append(path)
    ddp.barrier()
    if ddp.is_main_process():
        for path in replaced:
            with staged_artifact(path, overwrite=True) as staged:
                shutil.copy2(checkpoint.path, staged)
    ddp.barrier()
    return best


def _read_history(path: Path, last_epoch: int) -> list[dict[str, float]]:
    if not path.exists():
        return []
    return [row for row in json.loads(path.read_text()) if row["epoch"] <= last_epoch]


def _history_row(progress: dict[str, float], report: Report, names: list[str], patience: int):
    row = {**progress, "val/loss": report.loss, "patience_left": patience}
    row |= {f"val/{name}": value for name, value in report.metrics.items()}
    cutoffs = zip(names, report.thresholds.tolist(), strict=True)
    return row | {f"val/threshold/{name}": value for name, value in cutoffs}


def train(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    optim: OptimConfig,
    data: TrainingData,
    run_dir: Path,
    device: torch.device,
    *,
    resume: Checkpoint | None = None,
) -> dict[str, float]:
    """Train until the last epoch or until F1 stops improving. Returns the best metrics.

    ``resume`` must have passed ``require_resumable``, and ``model`` must have its weights.
    """
    torch.manual_seed(optim.seed)
    torch.set_float32_matmul_precision("high")
    sampler = train_loader.sampler
    assert isinstance(sampler, EpochSampler)
    class_names = data.fingerprint["class_names"]
    epoch_steps = steps_per_epoch(train_loader, optim)
    optimizer = build_optimizer(model, optim, device)
    scheduler = build_scheduler(optimizer, optim, epoch_steps)
    average = None if optim.ema_decay is None else WeightAverage(model, optim.ema_decay)
    loss_function = training_loss(sampler)

    first_epoch, best, history = 1, dict.fromkeys(BEST_CHECKPOINTS, -1.0), []
    patience = optim.early_stop_patience
    if resume is not None:
        first_epoch = resume.epoch + 1
        _restore_optimization(resume, optimizer, scheduler, average)
        best = _restore_best(resume, run_dir)
        history = _read_history(run_dir / "history.json", resume.epoch)
        if history and history[-1]["epoch"] == resume.epoch:
            patience = min(patience, int(history[-1]["patience_left"]))

    quiet = not ddp.is_main_process()
    for epoch in range(first_epoch, optim.epochs + 1):
        model.train()
        sampler.set_epoch(epoch)
        started = time.time()
        totals = torch.zeros(2, dtype=torch.float64, device=device)
        bar = tqdm(total=epoch_steps, desc=f"epoch {epoch}", leave=False, disable=quiet)
        batches = iter(train_loader)
        while window := list(itertools.islice(batches, optim.gradient_accumulation_steps)):
            loss, num_exams = training_step(
                model, optimizer, window, device, loss_function, optim.grad_clip_norm
            )
            if isinstance(scheduler, LambdaLR):
                scheduler.step()
            if average is not None:
                average.update()
            totals[0] += loss
            totals[1] += num_exams
            bar.update()
            if not quiet and bar.n % optim.log_every_steps == 0:
                bar.set_postfix(loss=f"{loss.item() / num_exams:.4f}", refresh=False)
        bar.close()
        loss_sum, exam_count = ddp.sum_over_ranks(totals).tolist()
        progress = {
            "train/loss_epoch": loss_sum / exam_count,
            "epoch": epoch,
            "epoch_time_s": time.time() - started,
            "lr": optimizer.param_groups[0]["lr"],
        }
        if epoch % optim.eval_val_every_epochs:
            continue

        if average is not None:
            average.swap()
        report = evaluate(model, val_loader, device, class_names)
        improved = [metric for metric, value in best.items() if report.metrics[metric] > value]
        best |= {metric: report.metrics[metric] for metric in improved}
        patience = optim.early_stop_patience if "f1/macro" in improved else patience - 1
        if isinstance(scheduler, ReduceLROnPlateau):
            f1 = report.metrics["f1/macro"]
            scheduler.step(f1 if math.isfinite(f1) else 0.0)
        if ddp.is_main_process():
            for metric in improved:
                save_checkpoint(
                    run_dir / BEST_CHECKPOINTS[metric],
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    epoch=epoch,
                    metrics=report.metrics,
                    thresholds=report.thresholds,
                    data=data,
                    live_model_state=None if average is None else average.state_dict(),
                )
            history.append(_history_row(progress, report, class_names, patience))
            write_json_atomic(run_dir / "history.json", history, overwrite=True)
            tqdm.write(f"[epoch-metrics] {json.dumps(history[-1])}")
        if average is not None:
            average.swap()
        if patience <= 0:
            if not quiet:
                tqdm.write(f"early stop at epoch {epoch}")
            break
    return best
