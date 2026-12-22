"""Single source of truth for the LYNX-ECG HDF5 storage contract."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import h5py
import numpy as np
from pydantic import ValidationError

from lynx_ecg.config.dataset import DatasetConfig, normalize_legacy_config_payload
from lynx_ecg.data.beats import BoundaryType
from lynx_ecg.data.labels import validate_label_definition, validate_labels

VLEN_STR = h5py.string_dtype(encoding="utf-8")
EDGE_ORDERING, STORAGE_FORMAT = "src_lt_dst", "compact_nodes_v2"
_LABEL_CHUNK_ROWS = 1_048_576
_FORBIDDEN_DATASETS = ("edge_attr", "edge_index")


def decode_vlen_str(value: Any) -> str:
    return value.decode("utf-8") if isinstance(value, bytes) else str(value)


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    dtype: Any
    kind: Literal["exam", "exam_ptr", "beat", "graph", "node"]
    width_key: Literal["num_label_classes", "num_graph_leads"] | None = None
    required: bool = True


DATASET_SPECS: tuple[DatasetSpec, ...] = (
    DatasetSpec("exam_id", VLEN_STR, "exam"),
    DatasetSpec("exam_patient_id", VLEN_STR, "exam", required=False),
    DatasetSpec("exam_strat_fold", np.int8, "exam", required=False),
    DatasetSpec("exam_labels", np.uint8, "exam", width_key="num_label_classes"),
    DatasetSpec("exam_source_sampling_rate", np.int16, "exam", required=False),
    DatasetSpec("exam_scale", np.float32, "exam"),
    DatasetSpec("exam_lead_mask", np.uint16, "exam"),
    DatasetSpec("exam_lead_polarity", np.int8, "exam", width_key="num_graph_leads"),
    DatasetSpec("exam_n_edges", np.uint32, "exam"),
    DatasetSpec("exam_beat_ptr", np.int64, "exam_ptr"),
    DatasetSpec("exam_graph_ptr", np.int64, "exam_ptr"),
    DatasetSpec("exam_node_ptr", np.int64, "exam_ptr"),
    DatasetSpec("beat_start", np.uint32, "beat"),
    DatasetSpec("beat_end", np.uint32, "beat"),
    DatasetSpec("beat_rpeak", np.uint32, "beat"),
    DatasetSpec("graph_n_nodes", np.uint16, "graph"),
    DatasetSpec("node_t_sample", np.uint16, "node"),
    DatasetSpec("node_y_q", np.int16, "node"),
)
_BASE_ROOT_ATTRS = (
    "created_by_version",
    "created_at",
    "exam_label_taxonomy",
    "exam_label_names",
    "config_json",
)
_OPTIONAL_ATTRS = (
    "source_sampling_rate",
    "amplitude_normalization",
    "signal_filter",
    "signal_filter_highpass_hz",
    "signal_filter_lowpass_hz",
    "signal_filter_order",
)


def count_active_leads(masks: np.ndarray) -> np.ndarray:
    return np.bitwise_count(np.asarray(masks, dtype=np.uint16)).astype(np.int64)


def active_lead_positions(mask: int, num_graph_leads: int) -> np.ndarray:
    return np.array([i for i in range(num_graph_leads) if (mask >> i) & 1], dtype=np.int64)


def beat_boundary_types(num_beats: int) -> np.ndarray:
    if num_beats <= 1:
        return np.full(max(num_beats, 0), int(BoundaryType.ONLY_BEAT), dtype=np.int8)
    out = np.full(num_beats, int(BoundaryType.MIDDLE), dtype=np.int8)
    out[0], out[-1] = int(BoundaryType.FIRST), int(BoundaryType.LAST)
    return out


def derive_edge_attrs(
    edge_index: np.ndarray, node_t: np.ndarray, node_x: np.ndarray, edge_attr_names: list[str]
) -> np.ndarray:
    src, dst = edge_index[0], edge_index[1]
    sources = {"delta_t": node_t[dst] - node_t[src], "delta_y": node_x[dst, 0] - node_x[src, 0]}
    if unknown := [n for n in edge_attr_names if n not in sources]:
        raise ValueError(f"unsupported edge attribute {unknown[0]!r}")
    if not edge_attr_names:
        return np.empty((edge_index.shape[1], 0), dtype=np.float32)
    return np.stack([sources[n] for n in edge_attr_names], axis=1).astype(np.float32, copy=False)


def config_root_attrs(config: DatasetConfig) -> dict[str, Any]:
    """Config-derived HDF5 root attributes shared by writer and contract checks."""
    attrs: dict[str, Any] = {
        "dataset_source": config.dataset_source,
        "source_variant": config.source_variant,
        "sampling_rate": int(config.effective_sampling_rate),
        "segmentation_mode": "global_vcg",
        "node_reduction_method": config.node_reduction.method,
        "graph_type": config.graph.type,
        "graph_x_axis": config.graph.x_axis,
        "edge_ordering": EDGE_ORDERING,
        "rpeak_detection_method": config.rpeak_detection.method,
        "rpeak_polarity_mode": config.rpeak_detection.polarity_mode,
        "storage_format": STORAGE_FORMAT,
        "amplitude_quant_scale": int(config.graph.amplitude_quant_scale),
        "post_r_fraction": float(config.rpeak_detection.post_r_fraction),
        "graph_leads": np.asarray(config.graph_leads, dtype=np.int16),
        "node_feature_names": list(config.node_features),
        "edge_attr_names": list(config.graph.edge_attr_names),
    }
    if config.sampling_rate is not None:
        attrs["source_sampling_rate"] = int(config.sampling_rate)
    if (sf := config.signal_filter) is not None:
        attrs |= {
            "signal_filter": sf.method,
            "signal_filter_highpass_hz": float(sf.highpass_hz),
            "signal_filter_lowpass_hz": float(sf.lowpass_hz),
            "signal_filter_order": int(sf.order),
        }
    if config.amplitude_normalization is not None:
        attrs["amplitude_normalization"] = config.amplitude_normalization.method
    return attrs


def _attr_matches(actual: Any, expected: Any) -> bool:
    if isinstance(expected, list):
        return [decode_vlen_str(x) for x in actual] == expected
    if isinstance(expected, np.ndarray):
        return [int(x) for x in actual] == expected.tolist()
    return str(actual) == str(expected)


def _check_datasets(h5: h5py.File, path: Path) -> None:
    if str(h5.attrs.get("storage_format", "")) != STORAGE_FORMAT:
        raise ValueError(f"{path}: unsupported storage_format={h5.attrs.get('storage_format')!r}")
    if missing := [s.name for s in DATASET_SPECS if s.required and s.name not in h5]:
        raise ValueError(f"{path}: missing required datasets {missing}")
    if forbidden := [name for name in _FORBIDDEN_DATASETS if name in h5]:
        raise ValueError(f"{path}: unexpected dataset(s) {forbidden}")
    for s in DATASET_SPECS:
        if s.dtype is not VLEN_STR and s.name in h5 and h5[s.name].dtype != np.dtype(s.dtype):
            raise ValueError(f"{path}: {s.name} dtype={h5[s.name].dtype}, expected {s.dtype}")


def _check_attrs(h5: h5py.File, path: Path) -> DatasetConfig:
    if missing := [n for n in _BASE_ROOT_ATTRS if n not in h5.attrs]:
        raise ValueError(f"{path}: missing required root attributes {missing}")
    try:
        payload = json.loads(str(h5.attrs["config_json"]))
        config = DatasetConfig.model_validate(payload)
    except (TypeError, ValueError, ValidationError) as exc:
        raise ValueError(f"{path}: invalid config_json: {exc}") from exc
    if normalize_legacy_config_payload(payload) != json.loads(config.model_dump_json()):
        raise ValueError(f"{path}: config_json is not the canonical DatasetConfig payload")
    expected = config_root_attrs(config)
    for name, val in expected.items():
        if name not in h5.attrs or not _attr_matches(h5.attrs[name], val):
            raise ValueError(f"{path}: attr {name}={h5.attrs.get(name)!r} != {val!r}")
    target = config.node_reduction.vw_pip.target_nodes
    if h5.attrs.get("target_nodes", target) != target:
        raise ValueError(f"{path}: target_nodes disagrees with config_json")
    if extra := [n for n in _OPTIONAL_ATTRS if n not in expected and n in h5.attrs]:
        raise ValueError(f"{path}: unexpected optional attributes {extra}")
    return config


def _check_labels(h5: h5py.File, path: Path) -> int:
    names, _ = validate_label_definition(
        h5.attrs["exam_label_names"], h5.attrs["exam_label_taxonomy"], context=f"{path} labels"
    )
    n_exams, n_cls = int(h5["exam_id"].shape[0]), len(names)
    if h5["exam_labels"].shape != (n_exams, n_cls):
        raise ValueError(f"{path}: exam_labels shape={h5['exam_labels'].shape}")
    for start in range(0, n_exams, _LABEL_CHUNK_ROWS):
        stop = min(start + _LABEL_CHUNK_ROWS, n_exams)
        validate_labels(
            h5["exam_labels"][start:stop],
            shape=(stop - start, n_cls),
            context=f"{path} exam_labels",
        )
    return n_cls


def _check_shapes_and_rates(h5: h5py.File, path: Path, config: DatasetConfig, n_cls: int) -> None:
    n_exams = int(h5["exam_id"].shape[0])
    counts = {
        k: h5[c].shape[0]
        for k, c in (("beat", "beat_start"), ("graph", "graph_n_nodes"), ("node", "node_t_sample"))
    }
    axes = {"exam": (n_exams,), "exam_ptr": (n_exams + 1,), **{k: (v,) for k, v in counts.items()}}
    widths = {
        None: (),
        "num_label_classes": (n_cls,),
        "num_graph_leads": (len(config.graph_leads),),
    }
    for s in DATASET_SPECS:
        if s.name in h5 and h5[s.name].shape != (exp := axes[s.kind] + widths[s.width_key]):
            raise ValueError(f"{path}: {s.name} shape={h5[s.name].shape}, expected {exp}")
    for k, total in counts.items():
        ptr = h5[f"exam_{k}_ptr"]
        if int(ptr[0]) != 0 or int(ptr[-1]) != total:
            raise ValueError(f"{path}: exam_{k}_ptr spans [{int(ptr[0])}, {int(ptr[-1])}]")
    if "exam_source_sampling_rate" not in h5:
        if config.sampling_rate is None:
            raise ValueError(f"{path}: mixed-rate source requires exam_source_sampling_rate")
        return
    rates = np.asarray(h5["exam_source_sampling_rate"][:])
    if np.any(rates <= 0):
        raise ValueError(f"{path}: non-positive exam_source_sampling_rate")
    if config.sampling_rate is not None and np.any(rates != config.sampling_rate):
        raise ValueError(f"{path}: exam_source_sampling_rate != expected {config.sampling_rate} Hz")


def require_dataset_contract(h5: h5py.File, h5_path: Path) -> DatasetConfig:
    """Validate structural, attribute, label, shape, and rate contracts of an HDF5 dataset."""
    _check_datasets(h5, h5_path)
    config = _check_attrs(h5, h5_path)
    n_cls = _check_labels(h5, h5_path)
    _check_shapes_and_rates(h5, h5_path, config, n_cls)
    return config
