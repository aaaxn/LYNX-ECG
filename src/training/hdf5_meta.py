from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import h5py
import numpy as np

from config.models import DatasetConfig
from dataset.schema import (
    STORAGE_FORMAT_COMPACT_V2,
    is_compact_v2_file,
    require_dataset_contract,
)

if TYPE_CHECKING:
    from config.train_models import ModelConfig


@dataclass(frozen=True)
class DatasetFingerprint:
    """The semantic identity of a dataset, for compatibility checks.

    Captures everything that must match for a model trained on one dataset to
    be validly evaluated on another: label/lead space, sampling rate, feature
    columns, amplitude normalization, stored graph type/x-axis, and the
    canonical active node-reducer signature.
    """

    num_classes: int
    num_leads: int
    class_names: list[str]
    sampling_rate: int
    node_feature_names: list[str]
    edge_attr_names: list[str]
    amplitude_normalization: str | None
    graph_type: str
    graph_x_axis: str
    node_reduction: dict[str, Any]
    compact_v2_spec: dict[str, Any] | None = None


@dataclass(frozen=True)
class HDF5Meta:
    num_classes: int
    num_leads: int
    class_names: list[str]
    strat_fold: np.ndarray | None
    exam_labels: np.ndarray
    sampling_rate: int
    total_exams: int
    total_graphs: int
    exam_ids: np.ndarray
    patient_ids: np.ndarray | None
    node_feature_names: list[str]
    edge_attr_names: list[str]
    graph_type: str
    graph_x_axis: str
    node_reduction: dict[str, Any]
    amplitude_normalization: str | None = None
    compact_v2_spec: dict[str, Any] | None = None

    @property
    def fingerprint(self) -> DatasetFingerprint:
        """Derive the semantic-identity fingerprint of this dataset."""
        return DatasetFingerprint(
            num_classes=self.num_classes,
            num_leads=self.num_leads,
            class_names=list(self.class_names),
            sampling_rate=self.sampling_rate,
            node_feature_names=list(self.node_feature_names),
            edge_attr_names=list(self.edge_attr_names),
            amplitude_normalization=self.amplitude_normalization,
            graph_type=self.graph_type,
            graph_x_axis=self.graph_x_axis,
            node_reduction=dict(self.node_reduction),
            compact_v2_spec=(None if self.compact_v2_spec is None else dict(self.compact_v2_spec)),
        )


def assert_fingerprints_compatible(
    reference: DatasetFingerprint,
    candidate: DatasetFingerprint,
    *,
    reference_label: str,
    candidate_label: str,
) -> None:
    """Raise ``ValueError`` if two dataset fingerprints are not identical.

    ``reference`` is the trusted baseline (the training dataset);
    ``candidate`` is the dataset being checked against it. The labels appear
    in the error prose.
    """
    if candidate.num_classes != reference.num_classes:
        raise ValueError(
            f"{candidate_label} has {candidate.num_classes} classes, "
            f"but {reference_label} has {reference.num_classes}"
        )
    if candidate.class_names != reference.class_names:
        raise ValueError(
            f"{candidate_label} label names {candidate.class_names} "
            f"do not match {reference_label} {reference.class_names}"
        )
    if candidate.num_leads != reference.num_leads:
        raise ValueError(
            f"{candidate_label} has {candidate.num_leads} leads, "
            f"but {reference_label} has {reference.num_leads}"
        )
    if candidate.sampling_rate != reference.sampling_rate:
        raise ValueError(
            f"{candidate_label} sampling_rate {candidate.sampling_rate} Hz "
            f"does not match {reference_label} {reference.sampling_rate} Hz"
        )
    if candidate.node_feature_names != reference.node_feature_names:
        raise ValueError(
            f"{candidate_label} node features {candidate.node_feature_names} "
            f"do not match {reference_label} {reference.node_feature_names}; "
            "the model would read the wrong (or missing) node_x columns."
        )
    if candidate.edge_attr_names != reference.edge_attr_names:
        raise ValueError(
            f"{candidate_label} edge attrs {candidate.edge_attr_names} "
            f"do not match {reference_label} {reference.edge_attr_names}"
        )
    if candidate.amplitude_normalization != reference.amplitude_normalization:
        raise ValueError(
            f"{candidate_label} amplitude_normalization "
            f"{candidate.amplitude_normalization!r} does not match "
            f"{reference_label} {reference.amplitude_normalization!r}; "
            "node-amplitude features live on different scales, so threshold "
            "calibration would not transfer."
        )
    if candidate.graph_type != reference.graph_type:
        raise ValueError(
            f"{candidate_label} graph_type {candidate.graph_type!r} does not match "
            f"{reference_label} {reference.graph_type!r}; stored adjacency semantics differ."
        )
    if candidate.graph_x_axis != reference.graph_x_axis:
        raise ValueError(
            f"{candidate_label} graph_x_axis {candidate.graph_x_axis!r} does not match "
            f"{reference_label} {reference.graph_x_axis!r}; visibility geometry differs."
        )
    if candidate.node_reduction != reference.node_reduction:
        raise ValueError(
            f"{candidate_label} node_reduction {candidate.node_reduction!r} does not match "
            f"{reference_label} {reference.node_reduction!r}; stored node semantics differ."
        )
    if candidate.compact_v2_spec != reference.compact_v2_spec:
        raise ValueError(
            f"{candidate_label} compact_v2_spec {candidate.compact_v2_spec!r} does not match "
            f"{reference_label} {reference.compact_v2_spec!r}; compact quantization, "
            "segmentation, or configured lead layout differs."
        )


def assert_test_meta_compatible(train_meta: HDF5Meta, test_meta: HDF5Meta) -> None:
    """Raise ``ValueError`` if a separate test dataset is incompatible with train."""
    assert_fingerprints_compatible(
        train_meta.fingerprint,
        test_meta.fingerprint,
        reference_label="train dataset",
        candidate_label="test_dataset",
    )


def assert_model_meta_compatible(model_config: ModelConfig, meta: HDF5Meta) -> None:
    """Raise ``ValueError`` when the model's input claims don't match the dataset.

    ``ModelConfig.in_channels`` / ``edge_dim`` declare what the HDF5 provides.
    """
    if model_config.in_channels != len(meta.node_feature_names):
        raise ValueError(
            f"model.in_channels={model_config.in_channels} but the dataset carries "
            f"{len(meta.node_feature_names)} node features {meta.node_feature_names}; "
            "fix the preset's model.in_channels (or rebuild the dataset)."
        )
    if model_config.edge_dim != len(meta.edge_attr_names):
        raise ValueError(
            f"model.edge_dim={model_config.edge_dim} but the dataset derives "
            f"{len(meta.edge_attr_names)} edge attrs {meta.edge_attr_names}; "
            "fix the preset's model.edge_dim (or rebuild the dataset)."
        )


def _read_representation_provenance(
    h5: h5py.File,
    h5_path: Path,
    config: DatasetConfig,
) -> tuple[str, str, dict[str, Any]]:
    reducer = config.node_reduction
    if reducer.method == "none":
        node_reduction: dict[str, Any] = {"method": "none"}
    else:
        active = getattr(reducer, reducer.method)
        if active is None:
            raise ValueError(f"{h5_path}: node_reduction has no active {reducer.method!r} config")
        node_reduction = {"method": reducer.method, **active.model_dump()}

    active_target_nodes = (
        getattr(getattr(reducer, reducer.method, None), "target_nodes", None)
        if reducer.method != "none"
        else None
    )
    root_target_nodes = h5.attrs.get("target_nodes")
    if root_target_nodes is not None and (
        active_target_nodes is None or int(root_target_nodes) != int(active_target_nodes)
    ):
        raise ValueError(
            f"{h5_path}: target_nodes={int(root_target_nodes)!r} disagrees with "
            f"config_json active reducer target_nodes={active_target_nodes!r}"
        )
    return config.graph.type, config.graph.x_axis, node_reduction


def read_hdf5_meta(h5_path: Path) -> HDF5Meta:
    with h5py.File(h5_path, "r") as f:
        config = require_dataset_contract(f, h5_path)
        graph_leads = list(f.attrs["graph_leads"])
        num_leads = max(int(max(graph_leads)) + 1, 1)
        strat_fold = f["exam_strat_fold"][:] if "exam_strat_fold" in f else None
        patient_ids = f["exam_patient_id"][:] if "exam_patient_id" in f else None
        compact = is_compact_v2_file(f)
        node_feature_names = [str(n) for n in f.attrs["node_feature_names"]]
        if not compact:
            num_node_features = int(f["node_x"].shape[1])
            if len(node_feature_names) != num_node_features:
                raise ValueError(
                    f"{h5_path}: node_feature_names attr lists {len(node_feature_names)} "
                    f"features {node_feature_names} but node_x has {num_node_features} "
                    "columns. The file is corrupt or was built outside the standard pipeline."
                )
        total_graphs = (
            int(f["graph_n_nodes"].shape[0]) if compact else int(f["graph_exam_index"].shape[0])
        )
        norm_attr = f.attrs.get("amplitude_normalization")
        amplitude_normalization = str(norm_attr) if norm_attr is not None else None
        graph_type, graph_x_axis, node_reduction = _read_representation_provenance(
            f, h5_path, config
        )
        compact_v2_spec: dict[str, Any] | None = None
        if compact:
            compact_v2_spec = {
                "storage_format": STORAGE_FORMAT_COMPACT_V2,
                "amplitude_quant_scale": int(f.attrs["amplitude_quant_scale"]),
                "rpeak_detection_method": str(f.attrs["rpeak_detection_method"]),
                "post_r_fraction": float(f.attrs["post_r_fraction"]),
                "graph_leads": [int(lead) for lead in graph_leads],
            }
        return HDF5Meta(
            num_classes=int(f["exam_labels"].shape[1]),
            num_leads=num_leads,
            class_names=list(f.attrs["exam_label_names"]),
            strat_fold=strat_fold,
            exam_labels=f["exam_labels"][:].astype(np.uint8),
            sampling_rate=int(f.attrs["sampling_rate"]),
            total_exams=int(f["exam_id"].shape[0]),
            total_graphs=total_graphs,
            exam_ids=np.asarray(f["exam_id"].asstr()[:], dtype=str),
            patient_ids=patient_ids,
            node_feature_names=node_feature_names,
            edge_attr_names=[str(n) for n in f.attrs["edge_attr_names"]],
            amplitude_normalization=amplitude_normalization,
            graph_type=graph_type,
            graph_x_axis=graph_x_axis,
            node_reduction=node_reduction,
            compact_v2_spec=compact_v2_spec,
        )


def require_compatible_dataset(
    ckpt_state: dict[str, Any],
    h5_path: Path,
    *,
    ckpt_label: str = "checkpoint",
) -> HDF5Meta:
    """Validate that ``h5_path`` is semantically compatible with a checkpoint.

    Runs the full guard: (1) the checkpoint must carry a ``dataset_fingerprint``
    payload; (2) the payload must parse into :class:`DatasetFingerprint`; (3) the
    fingerprint must be compatible with the dataset's
    (``assert_fingerprints_compatible``); (4) the checkpoint's top-level
    ``class_names`` must match the dataset's class order (the per-class
    thresholds are keyed to that field, not to the fingerprint).
    Raises ``ValueError`` with an actionable message on any failure; returns
    the parsed :class:`HDF5Meta` on success.
    """
    meta = read_hdf5_meta(h5_path)

    ckpt_fingerprint = ckpt_state.get("dataset_fingerprint")
    if ckpt_fingerprint is None:
        raise ValueError(
            f"this {ckpt_label} has no 'dataset_fingerprint' payload, so its "
            "training-data semantics (sampling rate, feature columns, amplitude "
            "normalization) cannot be verified against the evaluation dataset. "
            "Re-train to produce a checkpoint that records its dataset fingerprint."
        )
    try:
        ckpt_fp = DatasetFingerprint(**ckpt_fingerprint)
    except TypeError as exc:
        raise ValueError(
            f"{ckpt_label} 'dataset_fingerprint' payload is malformed and cannot be parsed: {exc}"
        ) from exc

    assert_fingerprints_compatible(
        ckpt_fp,
        meta.fingerprint,
        reference_label=f"{ckpt_label}'s training dataset",
        candidate_label="evaluation dataset",
    )

    ckpt_class_names = ckpt_state.get("class_names")
    if ckpt_class_names is None or list(ckpt_class_names) != list(meta.class_names):
        raise ValueError(
            f"{ckpt_label} class_names "
            f"{list(ckpt_class_names) if ckpt_class_names is not None else None} "
            f"do not match the dataset class order {list(meta.class_names)}; "
            "per-class thresholds would be applied to the wrong labels."
        )

    return meta
