"""Checkpoint payload format, the single owner of write and read.

A checkpoint written by :func:`save_checkpoint` contains:

- ``model_state``: the unwrapped (non-DDP) ``state_dict``;
- ``model_hparams``: the model's constructor arguments (``None`` when the
  model does not expose ``hparams``, e.g. test stubs), making the file
  self-describing for :func:`reconstruct_model_from_ckpt`;
- ``optimizer_state`` / ``scheduler_state`` / ``epoch``;
- ``metrics``: the val metrics at save time;
- ``thresholds`` / ``class_names``: per-class decision thresholds tuned on
  val, aligned to the class order they were tuned for;
- ``dataset_fingerprint``: the training-dataset semantic identity (sampling
  rate, feature columns, amplitude normalization, class/lead space, stored
  graph type/x-axis, and node-reducer signature) persisted as a plain ``dict``
  so evaluation can fail closed before scoring a semantically different HDF5.
- ``symmetrize_edges``: whether the training run's ``ExamGraphDataset``
  symmetrized subgraph edges at load time (see
  :class:`training.dataset.ExamGraphDataset`). Consumers that rebuild graphs
  from the checkpoint (``evaluate``, analysis scripts) must construct their
  dataset with the same flag or their numbers are invalid; see
  :func:`training.hdf5_meta.require_compatible_dataset`.
- ``subgraph_representation``: the complete load-time beat-graph topology and
  edge-attribute policy. Consumers must resolve this field through
  :func:`resolve_subgraph_representation`; a missing field alone denotes the
  historical stored-visibility + derived-attribute behavior.
- ``split``: the split of the run, as a :class:`training.splits.SplitRecord`
  (``name``, ``exam_ids_sha256``, and a uint8 ``part`` code per exam of the
  training HDF5). Consumers resolve it through :func:`resolve_split_record`.
  :func:`training.splits.scorable_exams` uses it to refuse to score an exam that
  the training of the checkpoint saw. A checkpoint written before split records
  has no ``split`` key; it scores a whole file with no check.

Analysis scripts must rebuild models via
:func:`reconstruct_model_from_ckpt` rather than pattern-matching weight-key
shapes. Key-shape inference cannot recover dropout, GATv2 geometry, or the
encoder configuration, and silently breaks on any layer rename.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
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
    load_bounded_legacy_numpy_threshold_checkpoint_with_sha256,
    load_bounded_weights_checkpoint_with_sha256,
    map_tensor_leaves,
    validate_tensor_payload,
)
from models.hier_model import HierGNNModel
from training.splits import PART_TEST, SplitRecord

if TYPE_CHECKING:
    from training.hdf5_meta import DatasetFingerprint


def unwrap_model(model: nn.Module) -> nn.Module:
    """Peel runtime wrappers (``torch.compile``, DDP) off ``model``.

    Checkpoints must always store the plain module's ``state_dict``. An
    ``OptimizedModule`` prefixes every key with ``_orig_mod.`` and DDP with
    ``module.``, either of which would make the file unloadable by
    :func:`reconstruct_model_from_ckpt`. Wrappers can nest (the training CLI
    compiles the DDP-wrapped model), so unwrap iteratively until the bare
    module is reached.
    """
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
    """Return a primitive-container copy whose tensors are detached on CPU."""
    return map_tensor_leaves(value, lambda tensor: tensor.detach().cpu())


def save_checkpoint(
    path: Path,
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.ReduceLROnPlateau,
    epoch: int,
    metric_dict: dict[str, float],
    thresholds: np.ndarray,
    class_names: Sequence[str],
    dataset_fingerprint: DatasetFingerprint,
    symmetrize_edges: bool,
    subgraph_representation: SubgraphRepresentationConfig,
    split_record: SplitRecord,
) -> None:
    """Write the full checkpoint payload (see module docstring)."""
    base_model = unwrap_model(model)
    state = _canonicalize_tensors_to_cpu(
        {
            "model_state": base_model.state_dict(),
            "model_hparams": getattr(base_model, "hparams", None),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "epoch": int(epoch),
            "metrics": metric_dict,
            "thresholds": torch.as_tensor(thresholds, dtype=torch.float64),
            "class_names": list(class_names),
            "dataset_fingerprint": asdict(dataset_fingerprint),
            "symmetrize_edges": bool(symmetrize_edges),
            "subgraph_representation": subgraph_representation.model_dump(),
            "split": {
                "name": split_record.name,
                "exam_ids_sha256": split_record.exam_ids_sha256,
                "part": torch.from_numpy(np.asarray(split_record.part, dtype=np.uint8).copy()),
            },
        }
    )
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
    value = ckpt_state.get("symmetrize_edges", False)
    if not isinstance(value, bool):
        raise ValueError("checkpoint symmetrize_edges must be a boolean")
    return value


def resolve_subgraph_representation(
    ckpt_state: dict[str, Any],
) -> SubgraphRepresentationConfig:
    """Validate the checkpointed mode, with one explicit legacy default.

    Checkpoints written before this seam have no ``subgraph_representation``
    key and necessarily used stored visibility edges with derived attributes.
    A present but malformed payload is corruption and fails closed.
    """
    if "subgraph_representation" not in ckpt_state:
        return SubgraphRepresentationConfig()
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


_SPLIT_FIELDS = frozenset({"name", "exam_ids_sha256", "part"})
_HEX_DIGITS = frozenset("0123456789abcdef")


def resolve_split_record(ckpt_state: dict[str, Any]) -> SplitRecord | None:
    """Return the split record of a checkpoint, or ``None`` when it has none.

    A checkpoint written before split records has no ``split`` key. A present
    but malformed payload is corruption and raises ``ValueError``.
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
    digest = payload["exam_ids_sha256"]
    if not isinstance(digest, str) or len(digest) != 64 or not set(digest) <= _HEX_DIGITS:
        raise ValueError(f"{label}: exam_ids_sha256 must be 64 lowercase hex characters")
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
    return SplitRecord(name=name, exam_ids_sha256=digest, part=codes)


@dataclass(frozen=True)
class LoadedCheckpoint:
    """A validated checkpoint state and the digest of the exact bytes loaded."""

    state: dict[str, Any]
    sha256: str


def require_checkpoint_thresholds(ckpt_state: dict[str, Any], *, num_classes: int) -> np.ndarray:
    """Return deployable per-class thresholds or reject the checkpoint.

    Consumers that require validation-tuned operating points must not silently
    substitute a fixed threshold.  This validates the complete policy at that
    boundary, including its alignment with the consumer's class space.
    """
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


def load_checkpoint_with_sha256(
    ckpt_path: Path,
    *,
    allow_legacy_numpy_thresholds: bool = False,
) -> LoadedCheckpoint:
    """Stream-hash and bounded-load one stable open-file snapshot.

    Payload safety (primitive containers, dense CPU tensors, resource bounds)
    is already enforced by the bounded loader via ``validate_tensor_payload``;
    the checks below validate the checkpoint *format* on top of that. Historical
    NumPy thresholds are accepted only through the explicit compatibility flag;
    both paths retain ``weights_only=True``.
    """
    if allow_legacy_numpy_thresholds:
        state, digest = load_bounded_legacy_numpy_threshold_checkpoint_with_sha256(ckpt_path)
    else:
        state, digest = load_bounded_weights_checkpoint_with_sha256(ckpt_path)
    if not isinstance(state, dict):
        raise ValueError("checkpoint payload must be a dictionary")
    model_state = state.get("model_state")
    if model_state is not None and (
        not isinstance(model_state, dict)
        or any(
            not isinstance(key, str) or not torch.is_tensor(value)
            for key, value in model_state.items()
        )
    ):
        raise ValueError("checkpoint model_state must be a string-keyed tensor mapping")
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
    return LoadedCheckpoint(state=state, sha256=digest)


def load_checkpoint(
    ckpt_path: Path,
    *,
    allow_legacy_numpy_thresholds: bool = False,
) -> dict[str, Any]:
    """Load and validate a checkpoint payload onto CPU."""
    return load_checkpoint_with_sha256(
        ckpt_path,
        allow_legacy_numpy_thresholds=allow_legacy_numpy_thresholds,
    ).state


def load_model_state(model: nn.Module, state: dict[str, Any]) -> nn.Module:
    """Load ``state["model_state"]`` into ``model``; returns the unwrapped module."""
    if state.get("model_hparams") is not None:
        resolve_model_hparams(state["model_hparams"])
    base_model = unwrap_model(model)
    base_model.load_state_dict(state["model_state"])
    return base_model


_LEGACY_BEAT_ENCODER_HPARAMS = frozenset({"gin_layers", "gin_mlp_hidden"})
_CANONICAL_BEAT_ENCODER_HPARAMS = frozenset(
    {
        "beat_encoder",
        "beat_encoder_layers",
        "beat_encoder_mlp_hidden",
        "beat_encoder_heads",
    }
)

_LEGACY_ENCODER = "gine"
_LEGACY_HEADS = 4


def resolve_model_hparams(hparams: object) -> dict[str, Any]:
    """Return canonical model hparams, rejecting ambiguous mixed payloads.

    Unlike training presets, which are text files that were rewritten into the
    single current schema, checkpoints are binary artifacts of finished runs that
    cannot be edited in place. This rename is what keeps a model trained before
    the encoder became configurable loadable at all.
    """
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

    legacy = _LEGACY_BEAT_ENCODER_HPARAMS.intersection(normalized)
    canonical = _CANONICAL_BEAT_ENCODER_HPARAMS.intersection(normalized)
    if legacy and canonical:
        raise ValueError(
            "checkpoint 'model_hparams' mix legacy gin_* and canonical beat_encoder* fields"
        )
    if not legacy:
        return dict(normalized)
    if legacy != _LEGACY_BEAT_ENCODER_HPARAMS:
        missing = sorted(_LEGACY_BEAT_ENCODER_HPARAMS - legacy)
        raise ValueError(
            f"checkpoint has incomplete legacy beat-encoder hparams: missing={missing}"
        )

    migrated = dict(normalized)
    migrated["beat_encoder"] = _LEGACY_ENCODER
    migrated["beat_encoder_layers"] = migrated.pop("gin_layers")
    migrated["beat_encoder_mlp_hidden"] = migrated.pop("gin_mlp_hidden")
    migrated["beat_encoder_heads"] = _LEGACY_HEADS
    return migrated


def _reconstruct_model(
    ckpt_path: Path,
    loaded: LoadedCheckpoint,
    *,
    device: torch.device | None,
) -> HierGNNModel:
    state = loaded.state
    hparams = state.get("model_hparams")
    if hparams is None:
        raise ValueError(
            f"{ckpt_path}: checkpoint has no 'model_hparams' payload (written before "
            "checkpoints became self-describing). Re-train to produce a reconstructable "
            "checkpoint, or build the model explicitly and use load_model_state()."
        )
    hparams = resolve_model_hparams(hparams)
    state["model_hparams"] = hparams
    model = HierGNNModel(**hparams)
    model.load_state_dict(state["model_state"])
    if device is not None:
        model.to(device)
    return model


def reconstruct_model_from_ckpt_with_sha256(
    ckpt_path: Path,
    *,
    device: torch.device | None = None,
    allow_legacy_numpy_thresholds: bool = False,
) -> tuple[HierGNNModel, dict[str, Any], str]:
    """Rebuild a model and return the digest of the exact checkpoint bytes loaded."""
    loaded = load_checkpoint_with_sha256(
        Path(ckpt_path),
        allow_legacy_numpy_thresholds=allow_legacy_numpy_thresholds,
    )
    model = _reconstruct_model(Path(ckpt_path), loaded, device=device)
    return model, loaded.state, loaded.sha256


def reconstruct_model_from_ckpt(
    ckpt_path: Path,
    *,
    device: torch.device | None = None,
    allow_legacy_numpy_thresholds: bool = False,
) -> tuple[HierGNNModel, dict[str, Any]]:
    """Rebuild the exact :class:`HierGNNModel` a checkpoint was saved from.

    Returns ``(model, state)`` so callers also get ``thresholds``,
    ``class_names``, and ``epoch`` without re-loading the file. Raises
    ``ValueError`` for checkpoints without ``model_hparams`` (written before
    checkpoints became self-describing, or from a non-``HierGNNModel``
    training run); those cannot be reconstructed reliably and must be loaded
    manually with an explicitly constructed model.
    """
    model, state, _sha256 = reconstruct_model_from_ckpt_with_sha256(
        Path(ckpt_path),
        device=device,
        allow_legacy_numpy_thresholds=allow_legacy_numpy_thresholds,
    )
    return model, state
