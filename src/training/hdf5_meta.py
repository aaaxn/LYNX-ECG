from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import h5py
import numpy as np

from config.models import DatasetConfig
from dataset.schema import STORAGE_FORMAT_COMPACT_V2, require_dataset_contract

if TYPE_CHECKING:
    from config.train_models import ModelConfig


@dataclass(frozen=True)
class DatasetFingerprint:
    """Semantic identity of a compact_nodes_v2 dataset for compatibility checks."""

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
    amplitude_normalization: str | None
    compact_v2_spec: dict[str, Any]

    @property
    def fingerprint(self) -> DatasetFingerprint:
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
            compact_v2_spec=dict(self.compact_v2_spec),
        )


def assert_fingerprints_compatible(
    reference: DatasetFingerprint,
    candidate: DatasetFingerprint,
    *,
    reference_label: str,
    candidate_label: str,
) -> None:
    """Raise ``ValueError`` if two dataset fingerprints are not identical."""
    checks = (
        ("num_classes", "classes"),
        ("class_names", "label names"),
        ("num_leads", "leads"),
        ("sampling_rate", "sampling_rate"),
        ("node_feature_names", "node features"),
        ("edge_attr_names", "edge attrs"),
        ("amplitude_normalization", "amplitude_normalization"),
        ("graph_type", "graph_type"),
        ("graph_x_axis", "graph_x_axis"),
        ("node_reduction", "node_reduction"),
        ("compact_v2_spec", "compact_v2_spec"),
    )
    for attr, label in checks:
        cand_val = getattr(candidate, attr)
        ref_val = getattr(reference, attr)
        if cand_val != ref_val:
            raise ValueError(
                f"{candidate_label} {label} {cand_val!r} does not match "
                f"{reference_label} {ref_val!r}"
            )


def assert_test_meta_compatible(train_meta: HDF5Meta, test_meta: HDF5Meta) -> None:
    assert_fingerprints_compatible(
        train_meta.fingerprint,
        test_meta.fingerprint,
        reference_label="train dataset",
        candidate_label="test_dataset",
    )


def assert_model_meta_compatible(model_config: ModelConfig, meta: HDF5Meta) -> None:
    if model_config.in_channels != len(meta.node_feature_names):
        raise ValueError(
            f"model.in_channels={model_config.in_channels} but the dataset carries "
            f"{len(meta.node_feature_names)} node features {meta.node_feature_names}"
        )
    if model_config.edge_dim != len(meta.edge_attr_names):
        raise ValueError(
            f"model.edge_dim={model_config.edge_dim} but the dataset derives "
            f"{len(meta.edge_attr_names)} edge attrs {meta.edge_attr_names}"
        )


def _read_representation_provenance(
    h5: h5py.File,
    h5_path: Path,
    config: DatasetConfig,
) -> tuple[str, str, dict[str, Any]]:
    vw = config.node_reduction.vw_pip
    node_reduction: dict[str, Any] = {"method": "vw_pip", **vw.model_dump()}
    root_target_nodes = h5.attrs.get("target_nodes")
    if root_target_nodes is not None and int(root_target_nodes) != int(vw.target_nodes):
        raise ValueError(
            f"{h5_path}: target_nodes={int(root_target_nodes)!r} disagrees with "
            f"config_json target_nodes={vw.target_nodes!r}"
        )
    return config.graph.type, config.graph.x_axis, node_reduction


def read_hdf5_meta(h5_path: Path) -> HDF5Meta:
    with h5py.File(h5_path, "r") as f:
        config = require_dataset_contract(f, h5_path)
        graph_leads = [int(lead) for lead in f.attrs["graph_leads"]]
        num_leads = max(max(graph_leads) + 1, 1)
        strat_fold = f["exam_strat_fold"][:] if "exam_strat_fold" in f else None
        patient_ids = f["exam_patient_id"][:] if "exam_patient_id" in f else None
        node_feature_names = [str(n) for n in f.attrs["node_feature_names"]]
        norm_attr = f.attrs.get("amplitude_normalization")
        amplitude_normalization = str(norm_attr) if norm_attr is not None else None
        graph_type, graph_x_axis, node_reduction = _read_representation_provenance(
            f, h5_path, config
        )
        compact_v2_spec = {
            "storage_format": STORAGE_FORMAT_COMPACT_V2,
            "amplitude_quant_scale": int(f.attrs["amplitude_quant_scale"]),
            "rpeak_detection_method": str(f.attrs["rpeak_detection_method"]),
            "post_r_fraction": float(f.attrs["post_r_fraction"]),
            "graph_leads": graph_leads,
        }
        return HDF5Meta(
            num_classes=int(f["exam_labels"].shape[1]),
            num_leads=num_leads,
            class_names=list(f.attrs["exam_label_names"]),
            strat_fold=strat_fold,
            exam_labels=f["exam_labels"][:].astype(np.uint8),
            sampling_rate=int(f.attrs["sampling_rate"]),
            total_exams=int(f["exam_id"].shape[0]),
            total_graphs=int(f["graph_n_nodes"].shape[0]),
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
    """Validate that ``h5_path`` matches the checkpoint's dataset fingerprint and classes."""
    meta = read_hdf5_meta(h5_path)

    ckpt_fingerprint = ckpt_state.get("dataset_fingerprint")
    if ckpt_fingerprint is None:
        raise ValueError(
            f"this {ckpt_label} has no 'dataset_fingerprint' payload; cannot verify compatibility"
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
            f"do not match the dataset class order {list(meta.class_names)}"
        )

    return meta
