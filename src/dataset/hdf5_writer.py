"""Streaming writer for the current HDF5 dataset contract.

Layout (dual: per-exam table + per-graph indirection):

    exam_id              str   [E]
    exam_patient_id      str   [E]
    exam_strat_fold      i8    [E]
    exam_labels          u8    [E, C]
    exam_source_sampling_rate i16 [E]   # native rate before resampling

    graph_exam_index     i64   [G]
    graph_lead           i16   [G]
    graph_beat_index     i64   [G]
    graph_start_sample   i64   [G]
    graph_end_sample     i64   [G]
    graph_r_peak_sample  i64   [G]
    graph_boundary_type  i8    [G]
    graph_rpeak_polarity i8    [G]
    graph_original_num_nodes i64 [G]
    graph_reduced_num_nodes  i64 [G]
    graph_node_ptr       i64   [G + 1]
    graph_edge_ptr       i64   [G + 1]

    node_x               f32   [N, F]
    node_t               f32   [N]
    node_original_sample i64   [N]

    edge_index           i16   [2, M]   # local indices (src < dst)

``edge_index`` values are subgraph-local node indices, so int16 holds them
as long as every graph has at most ``INT16_MAX + 1`` nodes. The writer
enforces this per graph and fails loudly otherwise.

``edge_attr`` is NOT stored: the ``edge_attr_names`` attr declares which
attributes loaders must derive from ``node_t`` / ``node_x`` (see
:mod:`dataset.edge_attrs`).

Pointer arrays are CSR-style: graph ``g`` owns nodes
``[graph_node_ptr[g], graph_node_ptr[g+1])`` and edges
``[graph_edge_ptr[g], graph_edge_ptr[g+1])``.

The build (:mod:`cli.build`) writes each block of exams in two steps:
:meth:`DatasetWriter.append_exams` and :meth:`DatasetWriter.append_graphs`
buffer the exam and graph tables, and :meth:`BulkColumn.write` stores the node
and edge rows as chunks that :func:`encode_chunks` encoded. The rows after the
last full chunk carry over to the next block; :meth:`DatasetWriter.finalize`
writes them, the pointer arrays and the root attributes.
"""

from __future__ import annotations

import contextlib
import ctypes
import datetime
import json
import os
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from config.models import DEFAULT_POST_R_FRACTION, DatasetConfig, canonical_config_json
from dataset.labels import validate_label_definition
from dataset.schema import (
    COMPACT_V2_DATASET_SPECS,
    COMPACT_V2_REQUIRED_ROOT_ATTRS,
    DATASET_SPECS,
    EDGE_ORDERING,
    GRAPH_SCALAR_SPECS,
    REQUIRED_ROOT_ATTRS,
    STORAGE_FORMAT_COMPACT_V2,
)

_TABLE_FLUSH_GRAPHS = 1 << 20
_TABLE_CHUNK_ROWS = 1024
BULK_CHUNK_ROWS = 8192
BULK_DATASETS: dict[str, int] = {
    spec.name: 1 if spec.kind == "edge" else 0
    for spec in DATASET_SPECS
    if spec.kind in ("node", "edge")
}
COMPACT_V2_BULK_DATASETS: dict[str, int] = {
    spec.name: 0 for spec in COMPACT_V2_DATASET_SPECS if spec.kind in ("graph", "node")
}


def bulk_datasets_for_config(config: DatasetConfig) -> dict[str, int]:
    """Return the ``{dataset_name: chunk_axis}`` mapping for ``config``."""
    return COMPACT_V2_BULK_DATASETS if config.is_compact_v2 else BULK_DATASETS


_lzf_compress = ctypes.CDLL(h5py.h5z.__file__).lzf_compress
_lzf_compress.restype = ctypes.c_uint
_lzf_compress.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.c_void_p, ctypes.c_uint]
_LZF_SKIPPED_MASK = 0b10


def encode_chunks(
    data: np.ndarray, *, axis: int, compression: str
) -> tuple[bytes, np.ndarray, np.ndarray]:
    """Encode ``data`` as the stored bytes of consecutive full chunks.

    ``data`` spans whole chunks of :data:`BULK_CHUNK_ROWS` rows along
    ``axis``, except that the last chunk may be partial; it is padded with
    zeros, the HDF5 fill value, as HDF5 pads an edge chunk. With ``"lzf"``
    each chunk goes through the dataset's filter pipeline (byte shuffle, then
    h5py's LZF filter) by calling the same ``lzf_compress`` that h5py's
    filter calls. As in that filter, a chunk that LZF cannot shrink is stored
    shuffled but uncompressed, with the LZF bit set in its filter mask.
    Returns the concatenated payloads, their sizes, and their filter masks.
    """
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
        if axis == 0:
            chunk[: hi - lo] = data[lo:hi]
        else:
            chunk[:, : hi - lo] = data[:, lo:hi]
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


_GROW_BYTES = 1 << 30


class DeferredPayloadFile:
    """File object for h5py's ``fileobj`` driver that skips chunk payloads.

    An empty file is not truncated on open: on ext4, a truncate makes the
    final close flush all of the file's dirty pages.
    """

    def __init__(self, path: Path) -> None:
        self.fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o666)
        if os.fstat(self.fd).st_size:
            os.ftruncate(self.fd, 0)
        self.pos = 0
        self.size = 0
        self.expected = -1
        self.offsets: list[int] = []

    def seek(self, pos: int, whence: int = os.SEEK_SET) -> int:
        if whence == os.SEEK_END:
            pos += os.fstat(self.fd).st_size
        elif whence == os.SEEK_CUR:
            pos += self.pos
        self.pos = pos
        return pos

    def tell(self) -> int:
        return self.pos

    def read(self, n: int) -> bytes:
        data = os.pread(self.fd, n, self.pos)
        self.pos += len(data)
        return data

    def readinto(self, buffer) -> int:
        view = memoryview(buffer)
        n = os.preadv(self.fd, [view], self.pos)
        view[n:] = bytes(len(view) - n)
        self.pos += len(view)
        return len(view)

    def write(self, buffer) -> int:
        n = len(buffer)
        end = self.pos + n
        if (
            self.expected >= 0
            and np.frombuffer(buffer, dtype=np.uint8).ctypes.data == self.expected
        ):
            self.expected = -1
            self.offsets.append(self.pos)
            if end > self.size:
                self.size = end + _GROW_BYTES
                os.ftruncate(self.fd, self.size)
        else:
            view = memoryview(buffer).cast("B")
            written = 0
            while written < n:
                chunk_written = os.pwrite(self.fd, view[written:], self.pos + written)
                if chunk_written <= 0:
                    raise OSError(f"short os.pwrite at offset {self.pos + written}")
                written += chunk_written
            self.size = max(self.size, end)
        self.pos = end
        return n

    def truncate(self, size: int) -> None:
        os.ftruncate(self.fd, size)
        self.size = size

    def flush(self) -> None:
        pass

    def close(self) -> None:
        if self.fd >= 0:
            os.close(self.fd)
            self.fd = -1


class BulkColumn:
    def __init__(
        self,
        ds: h5py.Dataset,
        axis: int,
        compression: str,
        payload_file: DeferredPayloadFile | None = None,
    ) -> None:
        self.ds = ds
        self.axis = axis
        self.compression = compression
        self.payload_file = payload_file
        self.n_rows = 0
        self.n_chunks_written = 0
        empty_shape = list(ds.shape)
        empty_shape[axis] = 0
        self.carry = np.empty(empty_shape, dtype=ds.dtype)

    def write(
        self,
        payloads: memoryview | bytes,
        sizes: np.ndarray,
        masks: np.ndarray,
        *,
        defer: bool = False,
    ) -> np.ndarray | None:
        """With ``defer``, write only the chunk index and return the payload offsets.

        The caller must copy each payload to its offset (:class:`DeferredPayloadFile`).
        """
        shape = list(self.ds.shape)
        shape[self.axis] = self.n_rows
        if tuple(shape) != self.ds.shape:
            self.ds.resize(tuple(shape))
        offset = [0] * self.ds.ndim
        view = memoryview(payloads)
        deferred = self.payload_file if defer else None
        base = np.frombuffer(view, dtype=np.uint8).ctypes.data
        first = 0 if deferred is None else len(deferred.offsets)
        pos = 0
        write_chunk = self.ds.id.write_direct_chunk
        for size, mask in zip(sizes.tolist(), masks.tolist(), strict=True):
            offset[self.axis] = self.n_chunks_written * BULK_CHUNK_ROWS
            if deferred is not None:
                deferred.expected = base + pos
            write_chunk(tuple(offset), view[pos : pos + size], mask)
            pos += size
            self.n_chunks_written += 1
        if deferred is None:
            return None
        deferred.expected = -1
        offsets = np.array(deferred.offsets[first:], dtype=np.int64)
        del deferred.offsets[first:]
        if offsets.size != sizes.size:
            raise RuntimeError(
                f"{self.ds.name}: HDF5 did not pass every chunk payload to the file driver"
            )
        return offsets

    def flush(self) -> None:
        if self.carry.shape[self.axis] == 0:
            return
        self.write(*encode_chunks(self.carry, axis=self.axis, compression=self.compression))
        self.carry = self.carry[:0] if self.axis == 0 else self.carry[:, :0]


def next_carry(carry: np.ndarray, rows: np.ndarray, axis: int) -> np.ndarray:
    """Return the rows of ``carry + rows`` after their last full chunk."""
    n_new = rows.shape[axis]
    rem = (carry.shape[axis] + n_new) % BULK_CHUNK_ROWS
    joined = np.concatenate([carry, _take(rows, max(0, n_new - rem), n_new, axis)], axis)
    return _take(joined, joined.shape[axis] - rem, joined.shape[axis], axis)


def _take(a: np.ndarray, lo: int, hi: int, axis: int) -> np.ndarray:
    return a[lo:hi] if axis == 0 else a[:, lo:hi]


class DatasetWriter:
    """Append-only writer for the current HDF5 dataset contract."""

    def __init__(
        self,
        output_path: Path,
        *,
        config: DatasetConfig,
        label_taxonomy: str,
        label_names: tuple[str, ...],
        created_by_version: str,
        overwrite: bool = False,
        defer_payloads: bool = False,
    ) -> None:
        path = Path(output_path)
        validated_names, validated_taxonomy = validate_label_definition(
            label_names,
            label_taxonomy,
            context=f"writer {path}",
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

        self._node_feature_names = list(config.node_features)
        self._edge_attr_names = list(config.graph.edge_attr_names)

        widths = {
            "num_label_classes": len(self.label_names),
            "node_feature_dim": len(self._node_feature_names),
            "num_graph_leads": len(config.graph_leads),
        }
        self._compact_v2 = config.is_compact_v2
        specs = COMPACT_V2_DATASET_SPECS if self._compact_v2 else DATASET_SPECS
        bulk_map = bulk_datasets_for_config(config)
        self.payload_file: DeferredPayloadFile | None = None
        if defer_payloads:
            self.payload_file = DeferredPayloadFile(path)
            self._h5 = h5py.File(self.payload_file, "w")
        else:
            self._h5 = h5py.File(self.path, "w")
        bulk_kwargs: dict[str, Any] = {}
        if config.build.compression == "lzf":
            bulk_kwargs = {"compression": "lzf", "shuffle": True}
        for spec in specs:
            if spec.kind in ("graph_ptr", "exam_ptr"):
                continue
            bulk = spec.name in bulk_map
            rows = BULK_CHUNK_ROWS if bulk else _TABLE_CHUNK_ROWS
            if spec.kind == "edge":
                shape = (2, 0)
                maxshape = (2, None)
                chunks = (2, rows)
            elif spec.width_key is None:
                shape = (0,)
                maxshape = (None,)
                chunks = (rows,)
            else:
                width = widths[spec.width_key]
                shape = (0, width)
                maxshape = (None, width)
                chunks = (rows, max(width, 1))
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
            name: BulkColumn(self._h5[name], axis, self.compression, self.payload_file)
            for name, axis in bulk_map.items()
        }
        self._node_counts: list[np.ndarray] = []
        self._edge_counts: list[np.ndarray] = []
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

    def append_exams(
        self,
        *,
        exam_ids: list[str],
        patient_ids: list[str],
        strat_folds: np.ndarray,
        labels: np.ndarray,
        source_rates: np.ndarray,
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
        return start

    def append_graphs(
        self,
        scalars: dict[str, np.ndarray],
        node_counts: np.ndarray,
        edge_counts: np.ndarray,
        graph_exam_index: np.ndarray,
    ) -> None:
        self._buffer("graph_exam_index", np.asarray(graph_exam_index, dtype=np.int64))
        for spec in GRAPH_SCALAR_SPECS:
            self._buffer(spec.name, np.asarray(scalars[spec.name], dtype=spec.dtype))
        self._node_counts.append(np.asarray(node_counts, dtype=np.int32))
        self._edge_counts.append(np.asarray(edge_counts, dtype=np.int32))
        self._n_nodes += int(np.sum(node_counts, dtype=np.int64))
        self._n_edges += int(np.sum(edge_counts, dtype=np.int64))
        self._n_graphs += int(node_counts.size)
        self._pending_graphs += int(node_counts.size)
        if self._pending_graphs >= _TABLE_FLUSH_GRAPHS:
            self._flush_tables()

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
        start = self.append_exams(
            exam_ids=exam_ids,
            patient_ids=patient_ids,
            strat_folds=strat_folds,
            labels=labels,
            source_rates=source_rates,
        )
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
        n_graphs = int(np.sum(graphs_arr, dtype=np.int64))
        self._n_beats += n_beats
        self._n_graphs += n_graphs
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
        """Write pointer arrays and global attrs, then close the file."""
        self._flush_tables()
        for column in self.columns.values():
            column.flush()
        if self._compact_v2:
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
        else:
            for name, counts in (
                ("graph_node_ptr", self._node_counts),
                ("graph_edge_ptr", self._edge_counts),
            ):
                ptr = self._h5.create_dataset(name, shape=(self._n_graphs + 1,), dtype=np.int64)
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

        attrs["segmentation_mode"] = "global_vcg" if self._compact_v2 else "per_lead"
        attrs["node_reduction_method"] = self.config.node_reduction.method
        _method = self.config.node_reduction.method
        _sub = getattr(self.config.node_reduction, _method, None) if _method != "none" else None
        if _sub is not None and hasattr(_sub, "target_nodes"):
            attrs["target_nodes"] = int(_sub.target_nodes)
        attrs["graph_type"] = self.config.graph.type
        attrs["graph_x_axis"] = self.config.graph.x_axis
        attrs["graph_leads"] = np.asarray(self.config.graph_leads, dtype=np.int16)

        attrs["node_feature_names"] = list(self._node_feature_names)
        attrs["edge_attr_names"] = list(self._edge_attr_names)
        attrs["edge_ordering"] = EDGE_ORDERING

        attrs["exam_label_taxonomy"] = self.label_taxonomy
        attrs["exam_label_names"] = list(self.label_names)

        attrs["rpeak_detection_method"] = self.config.rpeak_detection.method
        attrs["rpeak_polarity_mode"] = self.config.rpeak_detection.polarity_mode

        if self._compact_v2:
            attrs["storage_format"] = STORAGE_FORMAT_COMPACT_V2
            attrs["amplitude_quant_scale"] = int(self.config.graph.amplitude_quant_scale or 0)
            attrs["post_r_fraction"] = float(
                self.config.rpeak_detection.post_r_fraction or DEFAULT_POST_R_FRACTION
            )
            attrs["n_beats_written"] = int(self._n_beats)

        attrs["config_json"] = canonical_config_json(self.config)

        attrs["n_graphs_written"] = int(self._n_graphs)
        attrs["n_nodes_written"] = int(self._n_nodes)
        attrs["n_edges_written"] = int(self._n_edges)
        attrs["n_exams_kept"] = int(self._n_exams)

        if summary:
            for key, value in summary.items():
                if isinstance(value, dict):
                    attrs[key] = json.dumps(value)
                else:
                    attrs[key] = value

        req_attrs = COMPACT_V2_REQUIRED_ROOT_ATTRS if self._compact_v2 else REQUIRED_ROOT_ATTRS
        missing_attrs = [name for name in req_attrs if name not in attrs]
        if missing_attrs:
            raise RuntimeError(
                f"DatasetWriter bug: required root attrs not written: {missing_attrs}"
            )

        self._h5.flush()
        self._h5.close()
        if self.payload_file is not None:
            self.payload_file.close()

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
            if self.payload_file is not None:
                self.payload_file.close()
