"""Single source of truth for the current HDF5 dataset contract.

Every dataset (name, dtype, axis kind), every required root attribute, and
every storage constraint are declared here once:

- :data:`DATASET_SPECS` drives dataset creation in
  :class:`dataset.hdf5_writer.DatasetWriter` and contract validation in
  :mod:`dataset.qa`.
- :data:`REQUIRED_ROOT_ATTRS` is the metadata contract: the writer
  self-checks it at finalize and readers validate files against it.
- :func:`require_dataset_contract` performs the fail-closed structural and
  bounded label validation shared by training and metadata readers.
- :class:`GraphSlice` is the shared per-graph read pattern (CSR pointer
  lookup + node/edge slicing + edge-attr derivation) for consumers that
  inspect individual graphs (visualization, analysis scripts).

Axis kinds (mirroring the layout docstring in :mod:`dataset.hdf5_writer`):

- ``"exam"``:      one row per exam            ``[E]`` / ``[E, C]``
- ``"graph"``:     one row per beat graph      ``[G]``
- ``"graph_ptr"``: CSR pointer arrays          ``[G + 1]``
- ``"node"``:      one row per node            ``[N]`` / ``[N, F]``
- ``"edge"``:      one column per edge         ``[2, M]``
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import h5py
import numpy as np
from pydantic import ValidationError

from config.models import DatasetConfig, canonical_config_dict
from dataset.beats import BoundaryType
from dataset.edge_attrs import compute_edge_attrs
from dataset.kernels import FEATURE_AMPLITUDE, FEATURE_DT_CONSECUTIVE, FEATURE_T_NORM_BEAT
from dataset.labels import validate_label_definition, validate_label_matrix
from dataset.nvg_int import (
    build_nvg_time_int_batch,
    fill_compact_node_features_batch,
)

VLEN_STR = h5py.string_dtype(encoding="utf-8")


def decode_vlen_str(value: Any) -> str:
    """Normalize one value read back from a :data:`VLEN_STR` dataset to ``str``.

    h5py yields ``bytes`` for variable-length UTF-8 datasets under plain
    indexing but ``str`` under an ``asstr()`` view, and NumPy scalar wrappers
    appear in either case.
    """
    return value.decode("utf-8") if isinstance(value, bytes) else str(value)


EDGE_INDEX_DTYPE = np.int16
MAX_NODES_PER_GRAPH = np.iinfo(EDGE_INDEX_DTYPE).max + 1
EDGE_ORDERING = "src_lt_dst"

STORAGE_FORMAT_V1 = "stored_v1"
STORAGE_FORMAT_COMPACT_V2 = "compact_nodes_v2"

AxisKind = Literal["exam", "exam_ptr", "beat", "graph", "graph_ptr", "node", "edge"]


@dataclass(frozen=True)
class DatasetSpec:
    """Declaration of one HDF5 dataset in the schema.

    ``width_key`` names the build-time width of a 2-D dataset (resolved by
    the writer from the dataset config); ``None`` means 1-D. ``graph_field``
    marks a per-graph scalar column and names the per-graph value it holds.
    """

    name: str
    dtype: Any
    kind: AxisKind
    width_key: Literal["num_label_classes", "node_feature_dim", "num_graph_leads"] | None = None
    graph_field: str | None = None
    required: bool = True


DATASET_SPECS: tuple[DatasetSpec, ...] = (
    DatasetSpec("exam_id", VLEN_STR, "exam"),
    DatasetSpec("exam_patient_id", VLEN_STR, "exam", required=False),
    DatasetSpec("exam_strat_fold", np.int8, "exam", required=False),
    DatasetSpec("exam_labels", np.uint8, "exam", width_key="num_label_classes"),
    DatasetSpec("exam_source_sampling_rate", np.int16, "exam", required=False),
    DatasetSpec("graph_exam_index", np.int64, "graph"),
    DatasetSpec("graph_lead", np.int16, "graph", graph_field="lead"),
    DatasetSpec("graph_beat_index", np.int64, "graph", graph_field="beat_index"),
    DatasetSpec("graph_start_sample", np.int64, "graph", graph_field="start_sample"),
    DatasetSpec("graph_end_sample", np.int64, "graph", graph_field="end_sample"),
    DatasetSpec("graph_r_peak_sample", np.int64, "graph", graph_field="r_peak_sample"),
    DatasetSpec("graph_boundary_type", np.int8, "graph", graph_field="boundary_type"),
    DatasetSpec("graph_rpeak_polarity", np.int8, "graph", graph_field="rpeak_polarity"),
    DatasetSpec("graph_original_num_nodes", np.int64, "graph", graph_field="original_num_nodes"),
    DatasetSpec("graph_reduced_num_nodes", np.int64, "graph", graph_field="reduced_num_nodes"),
    DatasetSpec("graph_node_ptr", np.int64, "graph_ptr"),
    DatasetSpec("graph_edge_ptr", np.int64, "graph_ptr"),
    DatasetSpec("node_x", np.float32, "node", width_key="node_feature_dim"),
    DatasetSpec("node_t", np.float32, "node"),
    DatasetSpec("node_original_sample", np.int64, "node"),
    DatasetSpec("edge_index", EDGE_INDEX_DTYPE, "edge"),
)

DATASET_NAMES: tuple[str, ...] = tuple(spec.name for spec in DATASET_SPECS if spec.required)

REQUIRED_DTYPES: dict[str, np.dtype] = {
    spec.name: np.dtype(spec.dtype) for spec in DATASET_SPECS if spec.dtype is not VLEN_STR
}

GRAPH_SCALAR_SPECS: tuple[DatasetSpec, ...] = tuple(
    spec for spec in DATASET_SPECS if spec.graph_field is not None
)

COMPACT_V2_DATASET_SPECS: tuple[DatasetSpec, ...] = (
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

COMPACT_V2_DATASET_NAMES: tuple[str, ...] = tuple(
    spec.name for spec in COMPACT_V2_DATASET_SPECS if spec.required
)

COMPACT_V2_REQUIRED_DTYPES: dict[str, np.dtype] = {
    spec.name: np.dtype(spec.dtype)
    for spec in COMPACT_V2_DATASET_SPECS
    if spec.dtype is not VLEN_STR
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
)

COMPACT_V2_REQUIRED_ROOT_ATTRS: tuple[str, ...] = (
    *REQUIRED_ROOT_ATTRS,
    "storage_format",
    "amplitude_quant_scale",
    "post_r_fraction",
)

_FEATURE_CODE_MAP = {
    "amplitude": FEATURE_AMPLITUDE,
    "t_norm_beat": FEATURE_T_NORM_BEAT,
    "dt_consecutive": FEATURE_DT_CONSECUTIVE,
}


def is_compact_v2_file(h5: h5py.File) -> bool:
    """Return True when ``h5`` declares the ``compact_nodes_v2`` storage contract."""
    return str(h5.attrs.get("storage_format", STORAGE_FORMAT_V1)) == STORAGE_FORMAT_COMPACT_V2


def popcount_u16(masks: np.ndarray) -> np.ndarray:
    """Return bit-population counts (int64) for a 1-D ``uint16`` lead-mask array."""
    arr = np.asarray(masks, dtype=np.uint16)
    out = np.zeros(arr.shape, dtype=np.int64)
    for bit in range(16):
        out += (arr >> bit) & 1
    return out


def active_lead_positions(mask: int, num_graph_leads: int) -> np.ndarray:
    """Return sorted bit positions in ``[0, num_graph_leads)`` set in ``mask``."""
    return np.array([i for i in range(num_graph_leads) if (mask >> i) & 1], dtype=np.int64)


def beat_boundary_types(num_beats: int) -> np.ndarray:
    """Return canonical ``BoundaryType`` int8 codes for ``0..num_beats-1``."""
    if num_beats <= 0:
        return np.empty(0, dtype=np.int8)
    if num_beats == 1:
        return np.array([int(BoundaryType.ONLY_BEAT)], dtype=np.int8)
    out = np.full(num_beats, int(BoundaryType.MIDDLE), dtype=np.int8)
    out[0] = int(BoundaryType.FIRST)
    out[-1] = int(BoundaryType.LAST)
    return out


def require_dataset_contract(h5: h5py.File, h5_path: Path) -> DatasetConfig:
    """Validate the structural and bounded label contract, then return the config.

    Supports both ``stored_v1`` (default) and ``compact_nodes_v2`` files.
    Validates the root label definition and every stored label value in bounded
    row chunks. Full graph-array invariants remain the responsibility of
    :mod:`dataset.qa`.
    """
    storage_format = str(h5.attrs.get("storage_format", STORAGE_FORMAT_V1))
    if storage_format not in (STORAGE_FORMAT_V1, STORAGE_FORMAT_COMPACT_V2):
        raise ValueError(
            f"{h5_path}: unsupported storage_format={storage_format!r}; expected "
            f"{STORAGE_FORMAT_V1!r} or {STORAGE_FORMAT_COMPACT_V2!r}"
        )
    compact = storage_format == STORAGE_FORMAT_COMPACT_V2

    required_datasets = COMPACT_V2_DATASET_NAMES if compact else DATASET_NAMES
    required_attrs = COMPACT_V2_REQUIRED_ROOT_ATTRS if compact else REQUIRED_ROOT_ATTRS
    required_dtypes = COMPACT_V2_REQUIRED_DTYPES if compact else REQUIRED_DTYPES

    missing_datasets = [name for name in required_datasets if name not in h5]
    if missing_datasets:
        raise ValueError(f"{h5_path}: missing required datasets {missing_datasets}")
    missing_attrs = [name for name in required_attrs if name not in h5.attrs]
    if missing_attrs:
        raise ValueError(f"{h5_path}: missing required root attributes {missing_attrs}")
    if "edge_attr" in h5:
        raise ValueError(
            f"{h5_path}: unexpected edge_attr dataset; edge attributes must be derived "
            "from node_t/node_x"
        )
    if compact and "edge_index" in h5:
        raise ValueError(
            f"{h5_path}: unexpected edge_index dataset in compact_nodes_v2 file; "
            "edges are reconstructed on-the-fly from node_t_sample and node_y_q"
        )
    for name, expected in required_dtypes.items():
        if name not in h5:
            continue
        actual = np.dtype(h5[name].dtype)
        if actual != expected:
            raise ValueError(f"{h5_path}: {name} dtype={actual}, expected {expected}")
    if not compact and (h5["edge_index"].ndim != 2 or h5["edge_index"].shape[0] != 2):
        raise ValueError(
            f"{h5_path}: edge_index shape={h5['edge_index'].shape}, expected (2, n_edges)"
        )

    label_names, _label_taxonomy = validate_label_definition(
        h5.attrs["exam_label_names"],
        h5.attrs["exam_label_taxonomy"],
        context=f"{h5_path} root label contract",
    )
    labels_ds = h5["exam_labels"]
    if labels_ds.ndim != 2:
        raise ValueError(f"{h5_path}: exam_labels shape={labels_ds.shape}, expected rank 2")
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

    raw_config = h5.attrs["config_json"]
    try:
        payload = json.loads(str(raw_config))
        config = DatasetConfig.model_validate(payload)
    except (TypeError, ValueError, ValidationError) as exc:
        raise ValueError(f"{h5_path}: config_json does not satisfy DatasetConfig: {exc}") from exc
    if config.is_compact_v2 != compact:
        raise ValueError(
            f"{h5_path}: storage_format={storage_format!r} disagrees with "
            f"config_json graph.storage={config.graph.storage!r}"
        )
    canonical_payload = canonical_config_dict(config)
    if payload != canonical_payload:
        raise ValueError(
            f"{h5_path}: config_json is not the complete canonical DatasetConfig payload"
        )

    expected_seg_mode = "global_vcg" if compact else "per_lead"
    expected_attrs: tuple[tuple[str, object], ...] = (
        ("dataset_source", config.dataset_source),
        ("source_variant", config.source_variant),
        ("sampling_rate", config.effective_sampling_rate),
        ("segmentation_mode", expected_seg_mode),
        ("node_reduction_method", config.node_reduction.method),
        ("graph_type", config.graph.type),
        ("graph_x_axis", config.graph.x_axis),
        ("edge_ordering", EDGE_ORDERING),
        ("rpeak_detection_method", config.rpeak_detection.method),
        ("rpeak_polarity_mode", config.rpeak_detection.polarity_mode),
    )
    if compact:
        expected_attrs = (
            *expected_attrs,
            ("storage_format", STORAGE_FORMAT_COMPACT_V2),
            ("amplitude_quant_scale", int(config.graph.amplitude_quant_scale or 0)),
            ("post_r_fraction", float(config.rpeak_detection.post_r_fraction or 0.0)),
        )
    for name, expected in expected_attrs:
        actual = h5.attrs[name]
        if str(actual) != str(expected):
            raise ValueError(
                f"{h5_path}: root attr {name}={actual!r} disagrees with "
                f"the current contract value {expected!r}"
            )

    expected_optional_attrs: tuple[tuple[str, object | None], ...] = (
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
    for name, expected in expected_optional_attrs:
        actual = h5.attrs.get(name)
        if expected is None and actual is not None:
            raise ValueError(f"{h5_path}: root attr {name}={actual!r} is absent from config_json")
        if expected is not None and (actual is None or str(actual) != str(expected)):
            raise ValueError(
                f"{h5_path}: root attr {name}={actual!r} disagrees with "
                f"config_json value {expected!r}"
            )

    _check_exam_source_sampling_rate(h5, h5_path, config, n_exams)

    graph_leads = [int(lead) for lead in h5.attrs["graph_leads"]]
    if graph_leads != config.graph_leads:
        raise ValueError(
            f"{h5_path}: graph_leads={graph_leads!r} disagrees with "
            f"config_json {config.graph_leads!r}"
        )
    node_features = [str(name) for name in h5.attrs["node_feature_names"]]
    if node_features != config.node_features:
        raise ValueError(
            f"{h5_path}: node_feature_names={node_features!r} disagrees with "
            f"config_json {config.node_features!r}"
        )
    edge_attrs = [str(name) for name in h5.attrs["edge_attr_names"]]
    if edge_attrs != config.graph.edge_attr_names:
        raise ValueError(
            f"{h5_path}: edge_attr_names={edge_attrs!r} disagrees with "
            f"config_json {config.graph.edge_attr_names!r}"
        )
    if compact:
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
                f"{h5_path}: mixed-rate source {config.source_variant!r} requires the "
                "exam_source_sampling_rate dataset"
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
            f"{h5_path}: exam_source_sampling_rate holds {found} Hz, but config_json "
            f"declares one source rate of {config.sampling_rate} Hz"
        )


@dataclass(frozen=True)
class GraphSlice:
    """One beat graph read out of a conforming HDF5 file.

    ``edge_index`` is returned as int64 **local** indices (``0..N-1`` within
    this graph), the canonical compute representation every consumer casts
    to anyway. ``edge_attr`` is derived per the file's ``edge_attr_names``
    attr (``None`` when the attr is empty).
    """

    graph_idx: int
    exam_idx: int
    lead: int
    beat_index: int
    boundary_type: int
    rpeak_polarity: int
    start_sample: int
    end_sample: int
    r_peak_sample: int
    original_num_nodes: int
    reduced_num_nodes: int
    node_x: np.ndarray
    node_t: np.ndarray
    node_original_sample: np.ndarray
    edge_index: np.ndarray
    edge_attr: np.ndarray | None
    sampling_rate: int

    @classmethod
    def from_hdf5(cls, h5: h5py.File, graph_idx: int) -> GraphSlice:
        if is_compact_v2_file(h5):
            return cls._from_compact_v2(h5, graph_idx)
        n_lo, n_hi = (int(v) for v in h5["graph_node_ptr"][graph_idx : graph_idx + 2])
        e_lo, e_hi = (int(v) for v in h5["graph_edge_ptr"][graph_idx : graph_idx + 2])

        node_x = np.asarray(h5["node_x"][n_lo:n_hi])
        node_t = np.asarray(h5["node_t"][n_lo:n_hi])
        edge_index = np.asarray(h5["edge_index"][:, e_lo:e_hi], dtype=np.int64)

        edge_attr_names = [str(n) for n in h5.attrs["edge_attr_names"]]
        edge_attr = (
            compute_edge_attrs(edge_index, node_t, node_x, edge_attr_names)
            if edge_attr_names
            else None
        )

        return cls(
            graph_idx=int(graph_idx),
            exam_idx=int(h5["graph_exam_index"][graph_idx]),
            lead=int(h5["graph_lead"][graph_idx]),
            beat_index=int(h5["graph_beat_index"][graph_idx]),
            boundary_type=int(h5["graph_boundary_type"][graph_idx]),
            rpeak_polarity=int(h5["graph_rpeak_polarity"][graph_idx]),
            start_sample=int(h5["graph_start_sample"][graph_idx]),
            end_sample=int(h5["graph_end_sample"][graph_idx]),
            r_peak_sample=int(h5["graph_r_peak_sample"][graph_idx]),
            original_num_nodes=int(h5["graph_original_num_nodes"][graph_idx]),
            reduced_num_nodes=int(h5["graph_reduced_num_nodes"][graph_idx]),
            node_x=node_x,
            node_t=node_t,
            node_original_sample=np.asarray(h5["node_original_sample"][n_lo:n_hi]),
            edge_index=edge_index,
            edge_attr=edge_attr,
            sampling_rate=int(h5.attrs["sampling_rate"]),
        )

    @classmethod
    def _from_compact_v2(cls, h5: h5py.File, graph_idx: int) -> GraphSlice:
        g_idx = int(graph_idx)
        exam_graph_ptr = h5["exam_graph_ptr"][:]
        exam_idx = int(np.searchsorted(exam_graph_ptr[1:], g_idx, side="right"))
        g_lo = int(exam_graph_ptr[exam_idx])
        g_hi = int(exam_graph_ptr[exam_idx + 1])
        b_lo = int(h5["exam_beat_ptr"][exam_idx])
        b_hi = int(h5["exam_beat_ptr"][exam_idx + 1])
        n_beats = b_hi - b_lo

        local_g = g_idx - g_lo
        lead_pos_idx = local_g // n_beats
        beat_idx = local_g % n_beats

        graph_leads = [int(v) for v in h5.attrs["graph_leads"]]
        mask = int(h5["exam_lead_mask"][exam_idx])
        active_pos = active_lead_positions(mask, len(graph_leads))
        pos = int(active_pos[lead_pos_idx])
        lead = int(graph_leads[pos])
        polarity = int(h5["exam_lead_polarity"][exam_idx, pos])

        exam_node_lo = int(h5["exam_node_ptr"][exam_idx])
        exam_counts = h5["graph_n_nodes"][g_lo:g_hi].astype(np.int64)
        node_offset = int(exam_counts[:local_g].sum())
        n_nodes = int(exam_counts[local_g])
        n_lo = exam_node_lo + node_offset
        n_hi = n_lo + n_nodes

        t_u16 = np.asarray(h5["node_t_sample"][n_lo:n_hi], dtype=np.uint16)
        y_i16 = np.asarray(h5["node_y_q"][n_lo:n_hi], dtype=np.int16)

        start_sample = int(h5["beat_start"][b_lo + beat_idx])
        end_sample = int(h5["beat_end"][b_lo + beat_idx])
        r_peak_sample = int(h5["beat_rpeak"][b_lo + beat_idx])
        boundary_type = int(beat_boundary_types(n_beats)[beat_idx])
        sampling_rate = int(h5.attrs["sampling_rate"])
        quant_scale = float(h5.attrs["amplitude_quant_scale"])
        feature_codes = np.array(
            [_FEATURE_CODE_MAP[str(n)] for n in h5.attrs["node_feature_names"]],
            dtype=np.int64,
        )

        node_ptr = np.array([0, n_nodes], dtype=np.int64)
        span_arr = np.array([end_sample - start_sample], dtype=np.int64)
        node_x, node_t = fill_compact_node_features_batch(
            t_u16, y_i16, node_ptr, span_arr, float(sampling_rate), quant_scale, feature_codes
        )
        edge_index_i16, _ = build_nvg_time_int_batch(
            t_u16.astype(np.int32), y_i16.astype(np.int32), node_ptr
        )
        edge_index = edge_index_i16.astype(np.int64)
        edge_attr_names = [str(n) for n in h5.attrs["edge_attr_names"]]
        edge_attr = (
            compute_edge_attrs(edge_index, node_t, node_x, edge_attr_names)
            if edge_attr_names
            else None
        )
        return cls(
            graph_idx=g_idx,
            exam_idx=exam_idx,
            lead=lead,
            beat_index=beat_idx,
            boundary_type=boundary_type,
            rpeak_polarity=polarity,
            start_sample=start_sample,
            end_sample=end_sample,
            r_peak_sample=r_peak_sample,
            original_num_nodes=end_sample - start_sample + 1,
            reduced_num_nodes=n_nodes,
            node_x=node_x,
            node_t=node_t,
            node_original_sample=t_u16.astype(np.int64) + start_sample,
            edge_index=edge_index,
            edge_attr=edge_attr,
            sampling_rate=sampling_rate,
        )


def graph_exam_boundaries(
    graph_exam_index: h5py.Dataset,
    num_exams: int,
    chunk_size: int = 1_048_576,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate graph ownership and return each exam's ``[start, end)`` graph range.

    Ownership is valid when ``graph_exam_index`` is a non-decreasing int64 vector
    in ``[0, num_exams)`` that names every exam.
    """
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")
    if graph_exam_index.ndim != 1 or np.dtype(graph_exam_index.dtype) != np.dtype(np.int64):
        raise ValueError(
            "graph_exam_index must be a 1-D int64 dataset; "
            f"got shape {graph_exam_index.shape}, dtype {graph_exam_index.dtype}"
        )

    starts = np.full(num_exams, -1, dtype=np.int64)
    previous: int | None = None
    range_failure: tuple[int, int] | None = None
    order_failure: tuple[int, int, int] | None = None

    num_graphs = int(graph_exam_index.shape[0])
    for lo in range(0, num_graphs, chunk_size):
        hi = min(lo + chunk_size, num_graphs)
        values = graph_exam_index[lo:hi]
        if values.size == 0:
            continue

        if range_failure is None:
            invalid = (values < 0) | (values >= num_exams)
            if np.any(invalid):
                offset = int(np.argmax(invalid))
                range_failure = (lo + offset, int(values[offset]))
        if range_failure is not None or order_failure is not None:
            continue

        first = int(values[0])
        if previous is not None and first < previous:
            order_failure = (lo, previous, first)
            continue
        decreases = values[1:] < values[:-1]
        if np.any(decreases):
            offset = int(np.argmax(decreases)) + 1
            order_failure = (lo + offset, int(values[offset - 1]), int(values[offset]))
            continue

        if first != previous:
            starts[first] = lo
        changes = np.flatnonzero(values[1:] != values[:-1]) + 1
        starts[values[changes]] = lo + changes
        previous = int(values[-1])

    if range_failure is not None:
        pos, value = range_failure
        raise ValueError(f"graph_exam_index[{pos}]={value} is outside [0, {num_exams})")
    if order_failure is not None:
        pos, prior, value = order_failure
        raise ValueError(
            "graph_exam_index must be non-decreasing "
            f"(decreases at graph {pos}: {prior} -> {value})"
        )

    if num_exams > 0 and starts.min() == -1:
        missing = int(starts.argmin())
        raise ValueError(
            "graph_exam_index must cover every exam in "
            f"[0, {num_exams}); first missing exam index {missing}"
        )

    ends = np.empty(num_exams, dtype=np.int64)
    ends[:-1] = starts[1:]
    ends[-1:] = num_graphs
    return starts, ends
