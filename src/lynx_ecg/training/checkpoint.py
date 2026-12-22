"""Training checkpoints: how they are saved and read, and how a model is rebuilt from one."""

from __future__ import annotations

import math
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LambdaLR, ReduceLROnPlateau
from torch.utils._pytree import tree_map_only

from lynx_ecg.config.training import SubgraphRepresentationConfig
from lynx_ecg.files import staged_artifact
from lynx_ecg.model.lynx import LynxECGModel
from lynx_ecg.training import ddp
from lynx_ecg.training.splits import Split

# Options of earlier models, with the only value that this model has. It has no option for them.
_FIXED_OPTIONS = {
    "cross_lead_mode": "none",
    "cross_lead_scorer_config": None,
    "phase2": "axial",
    "pooling": "class_queries",
    "beat_encoder": "graph_gps",
    "phase1_readout": "regional_v2",
    "node_rpeak_time": True,
    "node_geom_features": True,
    "global_rhythm_features": True,
    "beat_timing": True,
}
_REQUIRED = ("model_state", "model_hparams", "epoch", "metrics", "thresholds", "class_names")
_REQUIRED += ("dataset_fingerprint", "subgraph_representation")


@dataclass(frozen=True)
class TrainingData:
    """The data behind a model. A resumed run must have the same."""

    fingerprint: dict[str, Any]
    representation: SubgraphRepresentationConfig
    split: Split | None


@dataclass(frozen=True)
class Checkpoint:
    path: Path
    epoch: int
    metrics: dict[str, float]
    thresholds: np.ndarray
    model_options: dict[str, Any]
    data: TrainingData
    state: dict[str, Any]

    @classmethod
    def load(cls, path: Path | str) -> Checkpoint:
        path = Path(path)
        state = torch.load(path, map_location="cpu", weights_only=True)
        if missing := [name for name in _REQUIRED if name not in state]:
            raise ValueError(f"{path}: not a LYNX-ECG checkpoint, it has no {missing}")
        thresholds = np.asarray(state["thresholds"], dtype=np.float64)
        in_range = ((thresholds >= 0) & (thresholds <= 1)).all()
        if thresholds.shape != (len(state["class_names"]),) or not in_range:
            raise ValueError(f"{path}: needs one threshold from 0 to 1 per class")
        return cls(
            path=path,
            epoch=state["epoch"],
            metrics=state["metrics"],
            thresholds=thresholds,
            model_options=_current_options(state, path),
            data=TrainingData(
                fingerprint=state["dataset_fingerprint"],
                representation=SubgraphRepresentationConfig(**state["subgraph_representation"]),
                split=Split.from_checkpoint(state) if "split" in state else None,
            ),
            state=state,
        )

    def metric(self, name: str) -> float:
        """A validation metric, or -1 where it was not defined."""
        value = self.metrics.get(name, math.nan)
        return value if math.isfinite(value) else -1.0

    def build_model(self, device: torch.device | str = "cpu") -> LynxECGModel:
        model = LynxECGModel(**self.model_options)
        model.load_state_dict(self.state["model_state"])
        return model.to(device)

    def require_same_run(self, data: TrainingData, model: LynxECGModel) -> None:
        """Fail unless the checkpoint has this data and this architecture."""
        saved, current = LynxECGModel(**self.model_options).hparams, model.hparams
        different = [f"model.{name}" for name in current if saved[name] != current[name]]
        for field in fields(TrainingData):
            if getattr(self.data, field.name) != getattr(data, field.name):
                different.append(field.name)
        if different:
            raise ValueError(f"{self.path} is from another run, these differ: {different}")


def _current_options(state: dict[str, Any], path: Path) -> dict[str, Any]:
    options = {
        name: v for name, v in state["model_hparams"].items() if not name.startswith("gatv2_")
    }
    removed = {"symmetrize_edges": True} if state.get("symmetrize_edges") else {}
    for name, value in _FIXED_OPTIONS.items():
        if (saved := options.pop(name, value)) != value:
            removed[name] = saved
    if removed:
        raise ValueError(
            f"{path}: this version cannot build {removed}; "
            "use the branch archive/lynx-v1 or archive/lynx-v2"
        )
    return options


def save_checkpoint(
    path: Path,
    *,
    model: nn.Module,
    optimizer: Optimizer,
    scheduler: LambdaLR | ReduceLROnPlateau,
    epoch: int,
    metrics: dict[str, float],
    thresholds: np.ndarray,
    data: TrainingData,
    live_model_state: dict[str, Tensor] | None = None,
) -> None:
    """Write everything that scoring and resuming need, with all tensors on the CPU.

    ``live_model_state`` has the weights in training when ``model`` holds their average.
    """
    model = ddp.unwrap(model)
    assert isinstance(model, LynxECGModel) and data.split is not None
    state = {
        "model_state": model.state_dict(),
        "model_hparams": {k: v for k, v in model.hparams.items() if v is not None},
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict(),
        "epoch": epoch,
        "metrics": metrics,
        "thresholds": torch.as_tensor(thresholds, dtype=torch.float64),
        "class_names": data.fingerprint["class_names"],
        "dataset_fingerprint": data.fingerprint,
        "subgraph_representation": data.representation.model_dump(),
        "split": data.split.to_checkpoint(),
    }
    if live_model_state is not None:
        state["live_model_state"] = live_model_state
    with staged_artifact(path, overwrite=True) as staged:
        torch.save(tree_map_only(Tensor, Tensor.cpu, state), staged)
