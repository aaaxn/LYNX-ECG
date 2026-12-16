"""Single source of truth for the LYNX v3 (compact_nodes_v2) HDF5 contract."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import h5py
import numpy as np
from pydantic import ValidationError

from config.models import (
    DatasetConfig,
    canonical_config_dict,
    normalize_legacy_config_payload,
)
from dataset.beats import BoundaryType
from dataset.labels import validate_label_definition, validate_label_matrix

VLEN_STR = h5py.string_dtype(encoding="utf-8")

EDGE_INDEX_DTYPE = np.int16
MAX_NODES_PER_GRAPH = int(np.iinfo(EDGE_INDEX_DTYPE).max) + 1
EDGE_ORDERING = "src_lt_dst"
STORAGE_FORMAT_COMPACT_V2 = "compact_nodes_v2"

AxisKind = Literal["exam", "exam_ptr", "beat", "graph", "node"]


def decode_vlen_str(value: Any) -> str:
    return value.decode("utf-8") if isinstance(value, bytes) else str(value)


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    dtype: Any
    kind: AxisKind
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

DATASET_NAMES: tuple[str, ...] = tuple(spec.name for spec in DATASET_SPECS if spec.required)
REQUIRED_DTYPES: dict[str, np.dtype] = {
    spec.name: np.dtype(spec.dtype) for spec in DATASET_SPECS if spec.dtype is not VLEN_STR
}

_LABEL_VALIDATION_CHUNK_ROWS = 1_048_576

REQUIRED_ROOT_ATTRS: tuple[str, ...] = (
    "created_by_version",
    "created_at",
    "dataset_source",
    "source_variant",
    "sampling_rate",
    "segmentation_mode",
    "node_reduction_method",
    "graph_type",
    "graph_x_axis",
    "graph_leads",
    "node_feature_names",
    "edge_attr_names",
    "edge_ordering",
    "exam_label_taxonomy",
    "exam_label_names",
    "config_json",
    "rpeak_detection_method",
    "rpeak_polarity_mode",
    "storage_format",
    "amplitude_quant_scale",
    "post_r_fraction",
)


def popcount_u16(masks: np.ndarray) -> np.ndarray:
    arr = np.asarray(masks, dtype=np.uint16)
    out = np.zeros(arr.shape, dtype=np.int64)
    for bit in range(16):
        out += (arr >> bit) & 1
    return out


def active_lead_positions(mask: int, num_graph_leads: int) -> np.ndarray:
    return np.array([i for i in range(num_graph_leads) if (mask >> i) & 1], dtype=np.int64)


def beat_boundary_types(num_beats: int) -> np.ndarray:
    if num_beats <= 0:
        return np.empty(0, dtype=np.int8)
    if num_beats == 1:
        return np.array([int(BoundaryType.ONLY_BEAT)], dtype=np.int8)
    out = np.full(num_beats, int(BoundaryType.MIDDLE), dtype=np.int8)
    out[0] = int(BoundaryType.FIRST)
    out[-1] = int(BoundaryType.LAST)
    return out


def derive_edge_attrs(
    edge_index: np.ndarray,
    node_t: np.ndarray,
    node_x: np.ndarray,
    edge_attr_names: list[str],
) -> np.ndarray:
    src, dst = edge_index[0], edge_index[1]
    cols = []
    for name in edge_attr_names:
        if name == "delta_t":
            cols.append(node_t[dst] - node_t[src])
        elif name == "delta_y":
            cols.append(node_x[dst, 0] - node_x[src, 0])
        else:
            raise ValueError(f"unsupported edge attribute {name!r}")
    if not cols:
        return np.empty((edge_index.shape[1], 0), dtype=np.float32)
    return np.stack(cols, axis=1).astype(np.float32, copy=False)


def require_dataset_contract(h5: h5py.File, h5_path: Path) -> DatasetConfig:
    """Validate structural and bounded label contracts of a compact_nodes_v2 HDF5."""
    storage_format = str(h5.attrs.get("storage_format", ""))
    if storage_format != STORAGE_FORMAT_COMPACT_V2:
        raise ValueError(
            f"{h5_path}: unsupported storage_format={storage_format!r}; "
            f"LYNX v3 requires {STORAGE_FORMAT_COMPACT_V2!r} "
            "(check out branch 'archive/lynx-v2' for legacy stored_v1 files)"
        )

    missing_datasets = [name for name in DATASET_NAMES if name not in h5]
    if missing_datasets:
        raise ValueError(f"{h5_path}: missing required datasets {missing_datasets}")
    missing_attrs = [name for name in REQUIRED_ROOT_ATTRS if name not in h5.attrs]
    if missing_attrs:
        raise ValueError(f"{h5_path}: missing required root attributes {missing_attrs}")
    for forbidden in ("edge_attr", "edge_index"):
        if forbidden in h5:
            raise ValueError(f"{h5_path}: unexpected {forbidden} dataset in compact_nodes_v2 file")
    for name, expected in REQUIRED_DTYPES.items():
        if name in h5 and np.dtype(h5[name].dtype) != expected:
            raise ValueError(f"{h5_path}: {name} dtype={h5[name].dtype}, expected {expected}")

    label_names, _label_taxonomy = validate_label_definition(
        h5.attrs["exam_label_names"],
        h5.attrs["exam_label_taxonomy"],
        context=f"{h5_path} root label contract",
    )
    labels_ds = h5["exam_labels"]
    n_exams = int(h5["exam_id"].shape[0])
    expected_shape = (n_exams, len(label_names))
    if labels_ds.shape != expected_shape:
        raise ValueError(
            f"{h5_path}: exam_labels shape={labels_ds.shape}, expected {expected_shape}"
        )
    for start in range(0, n_exams, _LABEL_VALIDATION_CHUNK_ROWS):
        stop = min(start + _LABEL_VALIDATION_CHUNK_ROWS, n_exams)
        validate_label_matrix(
            labels_ds[start:stop],
            num_exams=stop - start,
            num_classes=len(label_names),
            context=f"{h5_path} exam_labels rows {start}:{stop}",
        )

    try:
        payload = json.loads(str(h5.attrs["config_json"]))
        config = DatasetConfig.model_validate(payload)
    except (TypeError, ValueError, ValidationError) as exc:
        raise ValueError(f"{h5_path}: config_json does not satisfy DatasetConfig: {exc}") from exc
    if normalize_legacy_config_payload(payload) != canonical_config_dict(config):
        raise ValueError(
            f"{h5_path}: config_json is not the complete canonical DatasetConfig payload"
        )

    expected_attrs: tuple[tuple[str, object], ...] = (
        ("dataset_source", config.dataset_source),
        ("source_variant", config.source_variant),
        ("sampling_rate", config.effective_sampling_rate),
        ("segmentation_mode", "global_vcg"),
        ("node_reduction_method", config.node_reduction.method),
        ("graph_type", config.graph.type),
        ("graph_x_axis", config.graph.x_axis),
        ("edge_ordering", EDGE_ORDERING),
        ("rpeak_detection_method", config.rpeak_detection.method),
        ("rpeak_polarity_mode", config.rpeak_detection.polarity_mode),
        ("storage_format", STORAGE_FORMAT_COMPACT_V2),
        ("amplitude_quant_scale", int(config.graph.amplitude_quant_scale)),
        ("post_r_fraction", float(config.rpeak_detection.post_r_fraction)),
    )
    for name, expected in expected_attrs:
        actual = h5.attrs[name]
        if str(actual) != str(expected):
            raise ValueError(
                f"{h5_path}: root attr {name}={actual!r} disagrees with expected {expected!r}"
            )

    expected_optional: tuple[tuple[str, object | None], ...] = (
        ("source_sampling_rate", config.sampling_rate),
        (
            "amplitude_normalization",
            config.amplitude_normalization.method
            if config.amplitude_normalization is not None
            else None,
        ),
        (
            "signal_filter",
            config.signal_filter.method if config.signal_filter is not None else None,
        ),
        (
            "signal_filter_highpass_hz",
            config.signal_filter.highpass_hz if config.signal_filter is not None else None,
        ),
        (
            "signal_filter_lowpass_hz",
            config.signal_filter.lowpass_hz if config.signal_filter is not None else None,
        ),
        (
            "signal_filter_order",
            config.signal_filter.order if config.signal_filter is not None else None,
        ),
    )
    for name, expected in expected_optional:
        actual = h5.attrs.get(name)
        if expected is None and actual is not None:
            raise ValueError(f"{h5_path}: root attr {name}={actual!r} is absent from config_json")
        if expected is not None and (actual is None or str(actual) != str(expected)):
            raise ValueError(
                f"{h5_path}: root attr {name}={actual!r} disagrees with config_json {expected!r}"
            )

    _check_exam_source_sampling_rate(h5, h5_path, config, n_exams)

    graph_leads = [int(lead) for lead in h5.attrs["graph_leads"]]
    if graph_leads != config.graph_leads:
        raise ValueError(f"{h5_path}: graph_leads={graph_leads!r} disagrees with config_json")
    if [str(n) for n in h5.attrs["node_feature_names"]] != config.node_features:
        raise ValueError(f"{h5_path}: node_feature_names disagrees with config_json")
    if [str(n) for n in h5.attrs["edge_attr_names"]] != config.graph.edge_attr_names:
        raise ValueError(f"{h5_path}: edge_attr_names disagrees with config_json")

    _check_compact_v2_structure(h5, h5_path, n_exams, len(graph_leads))
    return config


def _check_compact_v2_structure(
    h5: h5py.File, h5_path: Path, n_exams: int, num_graph_leads: int
) -> None:
    n_beats = int(h5["beat_start"].shape[0])
    n_graphs = int(h5["graph_n_nodes"].shape[0])
    n_nodes = int(h5["node_t_sample"].shape[0])
    expected_shapes = {
        "exam_scale": (n_exams,),
        "exam_lead_mask": (n_exams,),
        "exam_lead_polarity": (n_exams, num_graph_leads),
        "exam_n_edges": (n_exams,),
        "exam_beat_ptr": (n_exams + 1,),
        "exam_graph_ptr": (n_exams + 1,),
        "exam_node_ptr": (n_exams + 1,),
        "beat_start": (n_beats,),
        "beat_end": (n_beats,),
        "beat_rpeak": (n_beats,),
        "graph_n_nodes": (n_graphs,),
        "node_t_sample": (n_nodes,),
        "node_y_q": (n_nodes,),
    }
    for name, expected in expected_shapes.items():
        if h5[name].shape != expected:
            raise ValueError(f"{h5_path}: {name} shape={h5[name].shape}, expected {expected}")
    for ptr_name, total in (
        ("exam_beat_ptr", n_beats),
        ("exam_graph_ptr", n_graphs),
        ("exam_node_ptr", n_nodes),
    ):
        first, last = int(h5[ptr_name][0]), int(h5[ptr_name][-1])
        if first != 0 or last != total:
            raise ValueError(
                f"{h5_path}: {ptr_name} spans [{first}, {last}], expected [0, {total}]"
            )


def _check_exam_source_sampling_rate(
    h5: h5py.File, h5_path: Path, config: DatasetConfig, n_exams: int
) -> None:
    if "exam_source_sampling_rate" not in h5:
        if config.sampling_rate is None:
            raise ValueError(
                f"{h5_path}: mixed-rate source {config.source_variant!r} requires "
                "exam_source_sampling_rate"
            )
        return
    rates = np.asarray(h5["exam_source_sampling_rate"][:])
    if rates.shape != (n_exams,):
        raise ValueError(
            f"{h5_path}: exam_source_sampling_rate shape={rates.shape}, expected ({n_exams},)"
        )
    if np.any(rates <= 0):
        raise ValueError(f"{h5_path}: exam_source_sampling_rate holds non-positive rates")
    if config.sampling_rate is not None and np.any(rates != config.sampling_rate):
        found = sorted(int(r) for r in np.unique(rates))
        raise ValueError(
            f"{h5_path}: exam_source_sampling_rate holds {found} Hz, expected {config.sampling_rate} Hz"
        )
