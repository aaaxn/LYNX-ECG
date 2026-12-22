"""Runs a model over a loader and scores its predictions."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from scipy.special import expit
from torch import nn
from torch.nn.functional import binary_cross_entropy_with_logits
from torch.utils.data import DataLoader
from tqdm import tqdm

from lynx_ecg.evaluation.metrics import PRIMARY_METRICS, compute_metrics, tune_thresholds_per_class
from lynx_ecg.model.lynx import LynxECGModel
from lynx_ecg.training import ddp
from lynx_ecg.training.checkpoint import Checkpoint
from lynx_ecg.training.dataset import ExamGraphDataset
from lynx_ecg.training.graph_file import GraphFile
from lynx_ecg.training.splits import held_out_exams


@dataclass(frozen=True)
class Predictions:
    logits: np.ndarray
    labels: np.ndarray
    loss: float

    @property
    def probs(self) -> np.ndarray:
        return expit(self.logits.astype(np.float64))


@dataclass(frozen=True)
class Report:
    metrics: dict[str, float]
    loss: float
    thresholds: np.ndarray

    def require_finite(self) -> None:
        """Fail if a macro metric is undefined, which happens when no class has a positive exam."""
        if undefined := [m for m in PRIMARY_METRICS if not math.isfinite(self.metrics[m])]:
            raise ValueError(f"the scored exams do not define {undefined}")


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)


def autocast(device: torch.device) -> torch.autocast:
    return torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda")


def predict(model: nn.Module, loader: DataLoader, device: torch.device, desc: str) -> Predictions:
    """Predict every exam of the loader. In distributed runs each rank gets the exams of all."""
    was_training = model.training
    model.eval()
    totals = torch.zeros(2, dtype=torch.float64, device=device)
    no_exam = torch.empty((0, ddp.unwrap(model).num_classes), device=device)
    logits, labels = [no_exam], [no_exam]
    with torch.inference_mode():
        for batch in tqdm(loader, desc=desc, leave=False, disable=not ddp.is_main_process()):
            # Without the copy, a CPU run keeps the shared memory of every batch.
            target = batch.y.to(device, non_blocking=True, copy=True)
            with autocast(device):
                output = model(**batch.model_inputs(device)).logits
                loss = binary_cross_entropy_with_logits(output, target, reduction="sum")
            totals[0] += loss
            totals[1] += output.numel()
            logits.append(output.float())
            labels.append(target)
        total_loss, count = ddp.sum_over_ranks(totals).tolist()
        result = Predictions(
            logits=ddp.gather_rows(torch.cat(logits)).numpy(),
            labels=ddp.gather_rows(torch.cat(labels)).numpy().astype(np.int64),
            loss=total_loss / count,
        )
    model.train(was_training)
    return result


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    class_names: Sequence[str],
    *,
    thresholds: np.ndarray | None = None,
    desc: str = "eval",
) -> Report:
    """Score the exams of the loader, with thresholds tuned on them if none are given."""
    predictions = predict(model, loader, device, desc)
    if thresholds is None:
        thresholds = tune_thresholds_per_class(predictions.logits, predictions.labels)
    metrics = compute_metrics(predictions.labels, predictions.probs, thresholds, class_names)
    return Report(metrics, predictions.loss, thresholds)


def open_checkpoint(
    checkpoint_path: Path,
    dataset_path: Path,
    device: torch.device,
    *,
    exam_ids: Sequence[str] | None = None,
    test_part: bool = False,
) -> tuple[Checkpoint, LynxECGModel, ExamGraphDataset]:
    """Rebuild a trained model and open the exams of a file that it may be scored on."""
    checkpoint = Checkpoint.load(checkpoint_path)
    data = checkpoint.data
    file = GraphFile.read(dataset_path)
    file.require_same_data(data.fingerprint, str(checkpoint_path))
    exams = held_out_exams(data.split, file, exam_ids=exam_ids, test_part=test_part)
    model = checkpoint.build_model(device).eval()
    return checkpoint, model, ExamGraphDataset(file, exams, data.representation)
