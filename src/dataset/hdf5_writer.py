"""Streaming HDF5 writer for compact_nodes_v2 datasets."""

from __future__ import annotations

import contextlib
import ctypes
import datetime
import json
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from config.models import DatasetConfig, canonical_config_json
from dataset.labels import validate_label_definition
from dataset.schema import (
    DATASET_SPECS,
    EDGE_ORDERING,
    REQUIRED_ROOT_ATTRS,
    STORAGE_FORMAT_COMPACT_V2,
)

_TABLE_FLUSH_GRAPHS = 1 << 20
_TABLE_CHUNK_ROWS = 1024
BULK_CHUNK_ROWS = 8192
BULK_DATASETS: dict[str, int] = {
    spec.name: 0 for spec in DATASET_SPECS if spec.kind in ("graph", "node")
}

_lzf_compress = ctypes.CDLL(h5py.h5z.__file__).lzf_compress
_lzf_compress.restype = ctypes.c_uint
_lzf_compress.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.c_void_p, ctypes.c_uint]
_LZF_SKIPPED_MASK = 0b10


def encode_chunks(
    data: np.ndarray, *, axis: int = 0, compression: str
) -> tuple[bytes, np.ndarray, np.ndarray]:
    """Encode ``data`` as stored bytes of consecutive full chunks."""
    n_rows = data.shape[axis]
    n_chunks = -(-n_rows // BULK_CHUNK_ROWS)
    chunk_shape = list(data.shape)
    chunk_shape[axis] = BULK_CHUNK_ROWS
    itemsize = data.dtype.itemsize
    chunk = np.zeros(chunk_shape, dtype=data.dtype)
    nbytes = chunk.nbytes
    out = np.empty(nbytes, dtype=np.uint8)
    payloads: list[bytes] = []
    sizes = np.empty(n_chunks, dtype=np.int64)
    masks = np.zeros(n_chunks, dtype=np.uint32)
    for i in range(n_chunks):
        lo = i * BULK_CHUNK_ROWS
        hi = min(lo + BULK_CHUNK_ROWS, n_rows)
        if hi - lo < BULK_CHUNK_ROWS:
            chunk[...] = 0
        chunk[: hi - lo] = data[lo:hi]
        if compression != "lzf":
            payload = chunk.tobytes()
        else:
            shuffled = np.ascontiguousarray(chunk.view(np.uint8).reshape(-1, itemsize).T)
            n = _lzf_compress(shuffled.ctypes.data, nbytes, out.ctypes.data, nbytes)
            if n == 0:
                payload = shuffled.tobytes()
                masks[i] = _LZF_SKIPPED_MASK
            else:
                payload = out[:n].tobytes()
        payloads.append(payload)
        sizes[i] = len(payload)
    return b"".join(payloads), sizes, masks


class BulkColumn:
    def __init__(self, ds: h5py.Dataset, axis: int, compression: str) -> None:
        self.ds = ds
        self.axis = axis
        self.compression = compression
        self.n_rows = 0
        self.n_chunks_written = 0
        self.carry = np.empty((0,), dtype=ds.dtype)

    def write(self, payloads: memoryview | bytes, sizes: np.ndarray, masks: np.ndarray) -> None:
        if (self.n_rows,) != self.ds.shape:
            self.ds.resize((self.n_rows,))
        view = memoryview(payloads)
        pos = 0
        write_chunk = self.ds.id.write_direct_chunk
        for size, mask in zip(sizes.tolist(), masks.tolist(), strict=True):
            write_chunk((self.n_chunks_written * BULK_CHUNK_ROWS,), view[pos : pos + size], mask)
            pos += size
            self.n_chunks_written += 1

    def flush(self) -> None:
        if self.carry.size == 0:
            return
        self.write(*encode_chunks(self.carry, axis=0, compression=self.compression))
        self.carry = self.carry[:0]


def next_carry(carry: np.ndarray, rows: np.ndarray, axis: int = 0) -> np.ndarray:
    del axis
    n_new = rows.shape[0]
    rem = (carry.shape[0] + n_new) % BULK_CHUNK_ROWS
    joined = np.concatenate([carry, rows[max(0, n_new - rem) : n_new]])
    return joined[joined.shape[0] - rem :]


class DatasetWriter:
    """Append-only writer for compact_nodes_v2 HDF5 datasets."""

    def __init__(
        self,
        output_path: Path,
        *,
        config: DatasetConfig,
        label_taxonomy: str,
        label_names: tuple[str, ...],
        created_by_version: str,
        overwrite: bool = False,
    ) -> None:
        path = Path(output_path)
        validated_names, validated_taxonomy = validate_label_definition(
            label_names, label_taxonomy, context=f"writer {path}"
        )
        if path.exists() and not overwrite:
            raise FileExistsError(
                f"Output already exists: {path}. Pass overwrite=True or use --overwrite."
            )
        path.parent.mkdir(parents=True, exist_ok=True)

        self.path = path
        self.config = config
        self.label_taxonomy = validated_taxonomy
        self.label_names = validated_names
        self.created_by_version = created_by_version

        widths = {
            "num_label_classes": len(self.label_names),
            "num_graph_leads": len(config.graph_leads),
        }
        self._h5 = h5py.File(self.path, "w")
        bulk_kwargs: dict[str, Any] = (
            {"compression": "lzf", "shuffle": True} if config.build.compression == "lzf" else {}
        )
        for spec in DATASET_SPECS:
            if spec.kind == "exam_ptr":
                continue
            bulk = spec.name in BULK_DATASETS
            rows = BULK_CHUNK_ROWS if bulk else _TABLE_CHUNK_ROWS
            if spec.width_key is None:
                shape, maxshape, chunks = (0,), (None,), (rows,)
            else:
                width = widths[spec.width_key]
                shape, maxshape, chunks = (0, width), (None, width), (rows, max(width, 1))
            self._h5.create_dataset(
                spec.name,
                shape=shape,
                maxshape=maxshape,
                dtype=spec.dtype,
                chunks=chunks,
                **(bulk_kwargs if bulk else {}),
            )
        self.compression = config.build.compression
        self.columns = {
            name: BulkColumn(self._h5[name], axis, self.compression)
            for name, axis in BULK_DATASETS.items()
        }
        self._beats_per_exam: list[np.ndarray] = []
        self._graphs_per_exam: list[np.ndarray] = []
        self._nodes_per_exam: list[np.ndarray] = []
        self._pending: dict[str, list[np.ndarray]] = {}
        self._pending_graphs = 0
        self._n_exams = 0
        self._n_beats = 0
        self._n_graphs = 0
        self._n_nodes = 0
        self._n_edges = 0
        self._exam_id_to_index: dict[str, int] = {}

    @property
    def n_exams(self) -> int:
        return self._n_exams

    @property
    def n_graphs(self) -> int:
        return self._n_graphs

    @property
    def n_nodes(self) -> int:
        return self._n_nodes

    @property
    def n_edges(self) -> int:
        return self._n_edges

    def append_compact_exams(
        self,
        *,
        exam_ids: list[str],
        patient_ids: list[str],
        strat_folds: np.ndarray,
        labels: np.ndarray,
        source_rates: np.ndarray,
        exam_scale: np.ndarray,
        exam_lead_mask: np.ndarray,
        exam_lead_polarity: np.ndarray,
        exam_n_edges: np.ndarray,
        beats_per_exam: np.ndarray,
        graphs_per_exam: np.ndarray,
        nodes_per_exam: np.ndarray,
        beat_start: np.ndarray,
        beat_end: np.ndarray,
        beat_rpeak: np.ndarray,
    ) -> int:
        start = self._n_exams
        for offset, exam_id in enumerate(exam_ids):
            if self._exam_id_to_index.setdefault(exam_id, start + offset) != start + offset:
                raise ValueError(f"Duplicate exam_id={exam_id!r} in writer")
        self._buffer("exam_id", np.asarray(exam_ids, dtype=object))
        self._buffer("exam_patient_id", np.asarray(patient_ids, dtype=object))
        self._buffer("exam_strat_fold", np.asarray(strat_folds, dtype=np.int8))
        self._buffer("exam_labels", np.asarray(labels, dtype=np.uint8))
        self._buffer("exam_source_sampling_rate", np.asarray(source_rates, dtype=np.int16))
        self._n_exams += len(exam_ids)

        self._buffer("exam_scale", np.asarray(exam_scale, dtype=np.float32))
        self._buffer("exam_lead_mask", np.asarray(exam_lead_mask, dtype=np.uint16))
        self._buffer("exam_lead_polarity", np.asarray(exam_lead_polarity, dtype=np.int8))
        n_edges_arr = np.asarray(exam_n_edges, dtype=np.uint32)
        self._buffer("exam_n_edges", n_edges_arr)
        self._buffer("beat_start", np.asarray(beat_start, dtype=np.uint32))
        self._buffer("beat_end", np.asarray(beat_end, dtype=np.uint32))
        self._buffer("beat_rpeak", np.asarray(beat_rpeak, dtype=np.uint32))

        beats_arr = np.asarray(beats_per_exam, dtype=np.int64)
        graphs_arr = np.asarray(graphs_per_exam, dtype=np.int64)
        nodes_arr = np.asarray(nodes_per_exam, dtype=np.int64)
        self._beats_per_exam.append(beats_arr)
        self._graphs_per_exam.append(graphs_arr)
        self._nodes_per_exam.append(nodes_arr)

        n_beats = int(np.sum(beats_arr, dtype=np.int64))
        self._n_beats += n_beats
        self._n_graphs += int(np.sum(graphs_arr, dtype=np.int64))
        self._n_nodes += int(np.sum(nodes_arr, dtype=np.int64))
        self._n_edges += int(np.sum(n_edges_arr, dtype=np.int64))
        self._pending_graphs += max(n_beats, len(exam_ids))
        if self._pending_graphs >= _TABLE_FLUSH_GRAPHS:
            self._flush_tables()
        return start

    def _buffer(self, name: str, rows: np.ndarray) -> None:
        self._pending.setdefault(name, []).append(rows)

    def _flush_tables(self) -> None:
        for name, parts in self._pending.items():
            rows = np.concatenate(parts)
            ds = self._h5[name]
            start = ds.shape[0]
            stop = start + rows.shape[0]
            ds.resize((stop,) if rows.ndim == 1 else (stop, ds.shape[1]))
            ds[start:stop] = rows
        self._pending = {}
        self._pending_graphs = 0

    def finalize(self, *, summary: dict[str, Any] | None = None) -> None:
        self._flush_tables()
        for column in self.columns.values():
            column.flush()
        for name, counts in (
            ("exam_beat_ptr", self._beats_per_exam),
            ("exam_graph_ptr", self._graphs_per_exam),
            ("exam_node_ptr", self._nodes_per_exam),
        ):
            ptr = self._h5.create_dataset(name, shape=(self._n_exams + 1,), dtype=np.int64)
            ptr[0] = 0
            pos, total = 1, 0
            for part in counts:
                ptr[pos : pos + part.size] = total + np.cumsum(part, dtype=np.int64)
                total += int(np.sum(part, dtype=np.int64))
                pos += part.size

        attrs = self._h5.attrs
        attrs["created_by_version"] = self.created_by_version
        attrs["created_at"] = datetime.datetime.now(datetime.UTC).isoformat()
        attrs["dataset_source"] = self.config.dataset_source
        attrs["source_variant"] = self.config.source_variant
        attrs["sampling_rate"] = int(self.config.effective_sampling_rate)
        if self.config.sampling_rate is not None:
            attrs["source_sampling_rate"] = int(self.config.sampling_rate)
        if self.config.signal_filter is not None:
            sf = self.config.signal_filter
            attrs["signal_filter"] = sf.method
            attrs["signal_filter_highpass_hz"] = float(sf.highpass_hz)
            attrs["signal_filter_lowpass_hz"] = float(sf.lowpass_hz)
            attrs["signal_filter_order"] = int(sf.order)
        if self.config.amplitude_normalization is not None:
            attrs["amplitude_normalization"] = self.config.amplitude_normalization.method

        attrs["segmentation_mode"] = "global_vcg"
        attrs["node_reduction_method"] = self.config.node_reduction.method
        attrs["target_nodes"] = int(self.config.node_reduction.vw_pip.target_nodes)
        attrs["graph_type"] = self.config.graph.type
        attrs["graph_x_axis"] = self.config.graph.x_axis
        attrs["graph_leads"] = np.asarray(self.config.graph_leads, dtype=np.int16)
        attrs["node_feature_names"] = list(self.config.node_features)
        attrs["edge_attr_names"] = list(self.config.graph.edge_attr_names)
        attrs["edge_ordering"] = EDGE_ORDERING
        attrs["exam_label_taxonomy"] = self.label_taxonomy
        attrs["exam_label_names"] = list(self.label_names)
        attrs["rpeak_detection_method"] = self.config.rpeak_detection.method
        attrs["rpeak_polarity_mode"] = self.config.rpeak_detection.polarity_mode
        attrs["storage_format"] = STORAGE_FORMAT_COMPACT_V2
        attrs["amplitude_quant_scale"] = int(self.config.graph.amplitude_quant_scale)
        attrs["post_r_fraction"] = float(self.config.rpeak_detection.post_r_fraction)
        attrs["n_beats_written"] = int(self._n_beats)
        attrs["config_json"] = canonical_config_json(self.config)
        attrs["n_graphs_written"] = int(self._n_graphs)
        attrs["n_nodes_written"] = int(self._n_nodes)
        attrs["n_edges_written"] = int(self._n_edges)
        attrs["n_exams_kept"] = int(self._n_exams)

        if summary:
            for key, value in summary.items():
                attrs[key] = json.dumps(value) if isinstance(value, dict) else value

        missing = [name for name in REQUIRED_ROOT_ATTRS if name not in attrs]
        if missing:
            raise RuntimeError(f"DatasetWriter bug: required root attrs not written: {missing}")

        self._h5.flush()
        self._h5.close()

    def __enter__(self) -> DatasetWriter:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if not self._h5:
            return
        try:
            if exc_type is None:
                self.finalize()
        finally:
            if self._h5:
                with contextlib.suppress(Exception):
                    self._h5.close()
