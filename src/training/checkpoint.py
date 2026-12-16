"""Checkpoint payload format.

A checkpoint written by :func:`save_checkpoint` contains:

- ``model_state``: the unwrapped (non-DDP) ``state_dict``;
- ``model_hparams``: the model's constructor arguments (``None`` when the
  model does not expose ``hparams``). An argument set to ``None`` is left out,
  because its default is ``None``, so a new optional argument that is unset keeps
  the payload of older code;
- ``optimizer_state`` / ``scheduler_state`` / ``epoch``;
- ``metrics``: the val metrics at save time;
- ``thresholds`` / ``class_names``: per-class decision thresholds tuned on
  val, aligned to the class order they were tuned for;
- ``dataset_fingerprint``: the training-dataset semantic identity (sampling
  rate, feature columns, amplitude normalization, class/lead space, stored
  graph type/x-axis, and node-reducer signature) persisted as a plain ``dict``.
- ``symmetrize_edges``: whether the training run's ``ExamGraphDataset``
  symmetrized subgraph edges at load time (see
  :class:`training.dataset.ExamGraphDataset`). Consumers that rebuild graphs
  from the checkpoint (``evaluate``, analysis scripts) must construct their
  dataset with the same flag or their numbers are invalid; see
  :func:`training.hdf5_meta.require_compatible_dataset`.
- ``subgraph_representation``: the complete load-time beat-graph topology and
  edge-attribute policy. Consumers must resolve this field through
  :func:`resolve_subgraph_representation`.
- ``split``: the split of the run, as a :class:`training.splits.SplitRecord`
  (``name``, ``sorted_exam_ids_sha256``, and a uint8 ``part`` code per exam of
  the training HDF5, in exam ID order). Consumers resolve it through
  :func:`resolve_split_record`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast, get_args

import numpy as np
import torch
import torch.nn as nn
from pydantic import ValidationError

from config.train_models import SubgraphRepresentationConfig
from config.vocabulary import SplitName
from ecg_artifact_io import staged_artifact
from ecg_checkpoint_io import (
    load_bounded_weights_checkpoint,
    map_tensor_leaves,
    validate_tensor_payload,
)
from models.hier_model import LynxECGModel
from training.splits import PART_TEST, SplitRecord

if TYPE_CHECKING:
    from training.hdf5_meta import DatasetFingerprint


def unwrap_model(model: nn.Module) -> nn.Module:
    """Peel runtime wrappers (``torch.compile``, DDP) off ``model``."""
    while True:
        orig_mod = getattr(model, "_orig_mod", None)
        if orig_mod is not None:
            model = orig_mod
            continue
        if isinstance(model, nn.parallel.DistributedDataParallel):
            model = model.module
            continue
        return model


def _canonicalize_tensors_to_cpu(value: Any) -> Any:
    return map_tensor_leaves(value, lambda tensor: tensor.detach().cpu())


def save_checkpoint(
    path: Path,
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler | torch.optim.lr_scheduler.ReduceLROnPlateau,
    epoch: int,
    metric_dict: dict[str, float],
    thresholds: np.ndarray,
    class_names: Sequence[str],
    dataset_fingerprint: DatasetFingerprint,
    symmetrize_edges: bool,
    subgraph_representation: SubgraphRepresentationConfig,
    split_record: SplitRecord,
    live_model_state: dict[str, torch.Tensor] | None = None,
) -> None:
    """Write the full checkpoint payload (see module docstring)."""
    base_model = unwrap_model(model)
    hparams = getattr(base_model, "hparams", None)
    fp_dict = asdict(dataset_fingerprint)
    if fp_dict.get("compact_v2_spec") is None:
        fp_dict.pop("compact_v2_spec", None)
    raw_state: dict[str, Any] = {
        "model_state": base_model.state_dict(),
        "model_hparams": None
        if hparams is None
        else {k: v for k, v in hparams.items() if v is not None},
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict(),
        "epoch": int(epoch),
        "metrics": metric_dict,
        "thresholds": torch.as_tensor(thresholds, dtype=torch.float64),
        "class_names": list(class_names),
        "dataset_fingerprint": fp_dict,
        "symmetrize_edges": bool(symmetrize_edges),
        "subgraph_representation": subgraph_representation.model_dump(),
        "split": {
            "name": split_record.name,
            "sorted_exam_ids_sha256": split_record.sorted_exam_ids_sha256,
            "part": torch.from_numpy(np.asarray(split_record.part, dtype=np.uint8).copy()),
        },
    }
    if live_model_state is not None:
        raw_state["live_model_state"] = live_model_state
    state = _canonicalize_tensors_to_cpu(raw_state)
    validate_tensor_payload(state)
    with staged_artifact(path, overwrite=True) as staged_path:
        torch.save(state, staged_path)
        staged_state = load_checkpoint(staged_path)
        require_exact_fields(
            staged_state,
            frozenset(state),
            label="serialized checkpoint payload is malformed",
        )


_SUBGRAPH_REPRESENTATION_FIELDS = frozenset(
    {
        "adjacency",
        "edge_attributes",
    }
)


def require_exact_fields(
    payload: dict[str, Any],
    expected: frozenset[str],
    *,
    label: str,
) -> None:
    """Raise ``ValueError`` unless ``payload`` carries exactly the ``expected`` keys."""
    fields = frozenset(payload)
    if fields != expected:
        missing = sorted(expected - fields)
        extra = sorted(fields - expected)
        raise ValueError(f"{label}: missing={missing}, extra={extra}")


def resolve_symmetrize_edges(ckpt_state: dict[str, Any]) -> bool:
    if "symmetrize_edges" not in ckpt_state:
        raise ValueError("checkpoint has no 'symmetrize_edges' field")
    value = ckpt_state["symmetrize_edges"]
    if not isinstance(value, bool):
        raise ValueError("checkpoint symmetrize_edges must be a boolean")
    return value


def resolve_subgraph_representation(
    ckpt_state: dict[str, Any],
) -> SubgraphRepresentationConfig:
    """Validate the checkpointed mode. A missing or malformed payload fails closed."""
    if "subgraph_representation" not in ckpt_state:
        raise ValueError("checkpoint has no 'subgraph_representation' payload")
    payload = ckpt_state["subgraph_representation"]
    if not isinstance(payload, dict):
        raise ValueError(
            "checkpoint 'subgraph_representation' payload is malformed: expected a mapping"
        )

    require_exact_fields(
        payload,
        _SUBGRAPH_REPRESENTATION_FIELDS,
        label="checkpoint 'subgraph_representation' payload is malformed",
    )

    try:
        return SubgraphRepresentationConfig.model_validate(payload)
    except (TypeError, ValidationError) as exc:
        raise ValueError(
            f"checkpoint 'subgraph_representation' payload is malformed: {exc}"
        ) from exc


_SPLIT_FIELDS = frozenset({"name", "sorted_exam_ids_sha256", "part"})
_HEX_DIGITS = frozenset("0123456789abcdef")


def resolve_split_record(ckpt_state: dict[str, Any]) -> SplitRecord | None:
    """Return the split record of a checkpoint, or ``None`` when it has none.

    A present but malformed payload is corruption and raises ``ValueError``.
    """
    if "split" not in ckpt_state:
        return None
    payload = ckpt_state["split"]
    label = "checkpoint 'split' payload is malformed"
    if not isinstance(payload, dict):
        raise ValueError(f"{label}: expected a mapping")
    require_exact_fields(payload, _SPLIT_FIELDS, label=label)
    name = payload["name"]
    if name not in get_args(SplitName):
        raise ValueError(f"{label}: name must be one of {get_args(SplitName)}, got {name!r}")
    digest = payload["sorted_exam_ids_sha256"]
    if not isinstance(digest, str) or len(digest) != 64 or not set(digest) <= _HEX_DIGITS:
        raise ValueError(f"{label}: sorted_exam_ids_sha256 must be 64 lowercase hex characters")
    part = payload["part"]
    if (
        not torch.is_tensor(part)
        or part.layout is not torch.strided
        or part.ndim != 1
        or part.dtype is not torch.uint8
    ):
        raise ValueError(f"{label}: part must be a dense rank-1 uint8 tensor")
    codes = part.numpy()
    if codes.size and int(codes.max()) > PART_TEST:
        raise ValueError(f"{label}: part codes must be in 0..{PART_TEST}")
    return SplitRecord(name=name, sorted_exam_ids_sha256=digest, part=codes)


def require_checkpoint_thresholds(ckpt_state: dict[str, Any], *, num_classes: int) -> np.ndarray:
    """Return deployable per-class thresholds or reject the checkpoint."""
    thresholds = ckpt_state.get("thresholds")
    if thresholds is None:
        raise ValueError("checkpoint has no per-class thresholds")

    values = np.asarray(thresholds)
    if values.ndim != 1:
        raise ValueError("checkpoint thresholds must be rank-1")
    if values.shape[0] != num_classes:
        raise ValueError(
            f"checkpoint thresholds must contain {num_classes} classes; got {values.shape[0]}"
        )

    try:
        values = values.astype(np.float64, copy=True)
    except (TypeError, ValueError) as exc:
        raise ValueError("checkpoint thresholds must be numeric") from exc
    if not np.all(np.isfinite(values)):
        raise ValueError("checkpoint thresholds must be finite")
    if not np.all((values >= 0.0) & (values <= 1.0)):
        raise ValueError("checkpoint thresholds must be in [0, 1]")
    return values


def load_checkpoint(ckpt_path: Path) -> dict[str, Any]:
    """Bounded-load and validate a checkpoint payload onto CPU."""
    state = load_bounded_weights_checkpoint(ckpt_path)
    if not isinstance(state, dict):
        raise ValueError("checkpoint payload must be a dictionary")
    for state_field in ("model_state", "live_model_state"):
        tensor_map = state.get(state_field)
        if tensor_map is not None and (
            not isinstance(tensor_map, dict)
            or any(
                not isinstance(key, str) or not torch.is_tensor(value)
                for key, value in tensor_map.items()
            )
        ):
            raise ValueError(f"checkpoint {state_field} must be a string-keyed tensor mapping")
    for field in ("optimizer_state", "scheduler_state", "dataset_fingerprint"):
        if field in state and not isinstance(state[field], dict):
            raise ValueError(f"checkpoint {field} must be a dictionary")
    thresholds = state.get("thresholds")
    if thresholds is not None and (
        not torch.is_tensor(thresholds)
        or thresholds.layout is not torch.strided
        or thresholds.ndim != 1
        or thresholds.dtype not in (torch.float32, torch.float64)
    ):
        raise ValueError("checkpoint thresholds must be a dense rank-1 floating tensor")
    resolve_symmetrize_edges(state)
    resolve_subgraph_representation(state)
    resolve_split_record(state)
    return state


def _normalize_hparams(hparams: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in resolve_model_hparams(hparams).items() if v is not None}


def validate_resume_checkpoint(
    ckpt_state: dict[str, Any],
    *,
    target_epochs: int,
    symmetrize_edges: bool,
    subgraph_representation: SubgraphRepresentationConfig,
    split_record: SplitRecord,
    expected_hparams: dict[str, Any] | None = None,
    ema_enabled: bool = False,
    allow_ema_warm_resume: bool = False,
    allow_equal_epoch: bool = False,
    label: str = "resume checkpoint",
) -> int:
    """Validate that ``ckpt_state`` can safely resume (or be retained in) a training run.

    Fails closed on missing split records, mismatched representation/dataset/hparams,
    out-of-range epochs, or missing ``live_model_state`` when resuming an EMA run
    without ``allow_ema_warm_resume=True``. Returns the checkpoint epoch.
    """
    for required in ("model_state", "optimizer_state", "scheduler_state", "epoch"):
        if required not in ckpt_state or ckpt_state[required] is None:
            raise ValueError(f"{label} is missing required field {required!r}")

    epoch = ckpt_state["epoch"]
    if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 1:
        raise ValueError(f"{label} has invalid epoch {epoch!r}")
    if allow_equal_epoch:
        if epoch > target_epochs:
            raise ValueError(
                f"{label} is from future epoch {epoch} > resume epoch {target_epochs}; "
                "refusing to mix artifacts across incompatible runs"
            )
    elif epoch >= target_epochs:
        raise ValueError(
            f"{label} is already at epoch {epoch}, which is >= target epochs "
            f"({target_epochs}); increase optim.epochs (or pass --epochs) to continue training"
        )

    ckpt_sym = resolve_symmetrize_edges(ckpt_state)
    if ckpt_sym != symmetrize_edges:
        raise ValueError(
            f"{label} symmetrize_edges={ckpt_sym} does not match preset "
            f"symmetrize_edges={symmetrize_edges}"
        )

    ckpt_rep = resolve_subgraph_representation(ckpt_state)
    if ckpt_rep != subgraph_representation:
        raise ValueError(
            f"{label} subgraph_representation={ckpt_rep.model_dump()} does not match "
            f"preset subgraph_representation={subgraph_representation.model_dump()}"
        )

    ckpt_split = resolve_split_record(ckpt_state)
    if ckpt_split is None:
        raise ValueError(
            f"{label} has no 'split' record; refusing to resume without split provenance"
        )
    if (
        ckpt_split.name != split_record.name
        or ckpt_split.sorted_exam_ids_sha256 != split_record.sorted_exam_ids_sha256
        or not np.array_equal(ckpt_split.part, split_record.part)
    ):
        raise ValueError(
            f"{label} split ({ckpt_split.name!r}, "
            f"{ckpt_split.sorted_exam_ids_sha256[:12]}) does not match the current run's split "
            f"({split_record.name!r}, {split_record.sorted_exam_ids_sha256[:12]})"
        )

    if expected_hparams is not None:
        raw_hparams = ckpt_state.get("model_hparams")
        if raw_hparams is None:
            raise ValueError(f"{label} has no 'model_hparams'; cannot verify architecture match")
        got_hp = _normalize_hparams(raw_hparams)
        exp_hp = _normalize_hparams(expected_hparams)
        if got_hp != exp_hp:
            diff_keys = sorted(
                k for k in set(got_hp) | set(exp_hp) if got_hp.get(k) != exp_hp.get(k)
            )
            raise ValueError(
                f"{label} model_hparams do not match preset architecture (differing keys: "
                f"{diff_keys})"
            )

    if ema_enabled and "live_model_state" not in ckpt_state and not allow_ema_warm_resume:
        raise ValueError(
            f"{label} has no 'live_model_state' (saved with EMA weights only); exact "
            "continuation requires a checkpoint that persisted live weights. Pass "
            "--resume-from-ema to perform an explicit warm continuation from EMA weights "
            "(resets AdamW first moment while keeping second-moment variance)."
        )

    return epoch


def load_model_state(
    model: nn.Module, state: dict[str, Any], *, key: str = "model_state"
) -> nn.Module:
    """Load ``state[key]`` into ``model``; returns the unwrapped module."""
    if state.get("model_hparams") is not None:
        resolve_model_hparams(state["model_hparams"])
    base_model = unwrap_model(model)
    base_model.load_state_dict(state[key])
    return base_model


def resolve_model_hparams(hparams: object) -> dict[str, Any]:
    """Return the model hparams of a checkpoint, rejecting removed legacy architectures."""
    if not isinstance(hparams, dict):
        raise ValueError("checkpoint 'model_hparams' payload must be a dictionary")
    if not all(isinstance(key, str) for key in hparams):
        raise ValueError("checkpoint 'model_hparams' keys must be strings")
    normalized = dict(cast("dict[str, Any]", hparams))
    cross_lead_mode = normalized.pop("cross_lead_mode", "none")
    scorer_config = normalized.pop("cross_lead_scorer_config", None)
    if cross_lead_mode != "none" or scorer_config is not None:
        raise ValueError(
            "checkpoint uses unsupported cross-lead architecture "
            f"(cross_lead_mode={cross_lead_mode!r}); only within-lead checkpoints "
            "with cross_lead_mode='none' and no scorer are supported"
        )
    has_legacy_gatv2 = any(
        k in normalized
        for k in ("gatv2_heads", "gatv2_layers", "gatv2_max_edge_step", "gatv2_edge_step_mode")
    )
    if "phase2" not in normalized and has_legacy_gatv2:
        raise ValueError(
            "checkpoint uses removed LYNX v1 phase2='gatv2'; "
            "check out branch 'archive/lynx-v1' to load LYNX v1 checkpoints"
        )
    phase2 = normalized.pop("phase2", "axial")
    if phase2 != "axial":
        raise ValueError(
            f"checkpoint uses removed LYNX v1 phase2={phase2!r}; "
            "check out branch 'archive/lynx-v1' to load LYNX v1 checkpoints"
        )
    if "pooling" not in normalized and has_legacy_gatv2:
        raise ValueError(
            "checkpoint uses removed LYNX v1 pooling='attention'; "
            "check out branch 'archive/lynx-v1' to load LYNX v1 checkpoints"
        )
    pooling = normalized.pop("pooling", "class_queries")
    if pooling != "class_queries":
        raise ValueError(
            f"checkpoint uses removed LYNX v1 pooling={pooling!r}; "
            "check out branch 'archive/lynx-v1' to load LYNX v1 checkpoints"
        )
    for legacy_key in (
        "gatv2_heads",
        "gatv2_layers",
        "gatv2_max_edge_step",
        "gatv2_edge_step_mode",
    ):
        normalized.pop(legacy_key, None)
    return normalized


def reconstruct_model_from_ckpt(
    ckpt_path: Path,
    *,
    device: torch.device | None = None,
) -> tuple[LynxECGModel, dict[str, Any]]:
    """Rebuild a model from a self-describing checkpoint; return it and the state."""
    state = load_checkpoint(Path(ckpt_path))
    hparams = state.get("model_hparams")
    if hparams is None:
        raise ValueError(
            f"{ckpt_path}: checkpoint has no 'model_hparams' payload (written before "
            "checkpoints became self-describing). Re-train to produce a reconstructable "
            "checkpoint, or build the model explicitly and use load_model_state()."
        )
    hparams = resolve_model_hparams(hparams)
    state["model_hparams"] = hparams
    model = LynxECGModel(**hparams)
    model.load_state_dict(state["model_state"])
    if device is not None:
        model.to(device)
    return model, state
