"""A tiny model, tiny graph files, and checkpoints that join them."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from lynx_ecg.config.training import OptimConfig, SubgraphRepresentationConfig
from lynx_ecg.model.lynx import LynxECGModel
from lynx_ecg.training.checkpoint import TrainingData, save_checkpoint
from lynx_ecg.training.dataset import ExamGraphDataset
from lynx_ecg.training.graph_file import GraphFile
from lynx_ecg.training.loop import build_optimizer, build_scheduler
from lynx_ecg.training.splits import Split
from tests.fixtures.synthetic_graph_hdf5 import write_current_hdf5

CLASS_NAMES = ("1dAVb", "RBBB", "LBBB", "SB", "AF", "ST")
CPU = torch.device("cpu")
DUAL = SubgraphRepresentationConfig()
CHAIN = SubgraphRepresentationConfig(adjacency="temporal_chain", edge_attributes="zero")


def tiny_model(seed: int = 0, **options: Any) -> LynxECGModel:
    torch.manual_seed(seed)
    defaults = {
        "num_classes": len(CLASS_NAMES),
        "num_leads": 2,
        "hidden_channels": 16,
        "beat_encoder_layers": 1,
        "beat_encoder_mlp_hidden": 32,
        "beat_encoder_heads": 2,
        "axial_layers": 1,
        "axial_heads": 2,
    }
    return LynxECGModel(**(defaults | options))


def write_graph_file(path: Path, n_exams: int = 12, **options: Any) -> GraphFile:
    """Exam ``i`` has the ID ``Ti`` and one label, class ``i`` modulo the number of classes."""
    options = {"label_names": CLASS_NAMES} | options
    return GraphFile.read(write_current_hdf5(path, n_exams=n_exams, **options))


def whole_dataset(
    file: GraphFile, representation: SubgraphRepresentationConfig = DUAL
) -> ExamGraphDataset:
    return ExamGraphDataset(file, np.arange(file.num_exams), representation)


def split_of(file: GraphFile, codes: list[int], name: Any = "split_patient_free") -> Split:
    """Split with a part code per exam, in exam ID order: 0 unused, 1 train, 2 val, 3 test."""
    return Split(name, file.exam_ids_sha256, np.array(codes, dtype=np.uint8))


def write_checkpoint(
    path: Path,
    file: GraphFile,
    *,
    split: Split | None = None,
    representation: SubgraphRepresentationConfig = DUAL,
    threshold: float = 0.5,
    seed: int = 0,
    epoch: int = 1,
    **model_options: Any,
) -> Path:
    """Save an untrained model. Without a split it says that it learned from another file."""
    model, optim = tiny_model(seed, **model_options), OptimConfig(epochs=2)
    optimizer = build_optimizer(model, optim, CPU)
    other_file = Split("split_paper", "of another file", np.array([1], dtype=np.uint8))
    save_checkpoint(
        path,
        model=model,
        optimizer=optimizer,
        scheduler=build_scheduler(optimizer, optim, 1),
        epoch=epoch,
        metrics={"f1/macro": 0.5},
        thresholds=np.full(len(file.class_names), threshold),
        data=TrainingData(file.fingerprint, representation, split or other_file),
    )
    return path
