"""Streaming HDF5 writer for LYNX-ECG beat-graph datasets."""

from __future__ import annotations

import contextlib
import datetime
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from lynx_ecg.config.dataset import DatasetConfig
from lynx_ecg.data.labels import validate_label_definition
from lynx_ecg.data.schema import DATASET_SPECS, config_root_attrs

_TABLE_CHUNK_ROWS, BULK_CHUNK_ROWS, _FLUSH_GRAPHS = 1024, 8192, 1 << 18
BULK_DATASETS: tuple[str, ...] = tuple(s.name for s in DATASET_SPECS if s.kind in ("graph", "node"))


class DatasetWriter:
    """Append-only writer for LYNX-ECG HDF5 datasets."""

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
        self.label_names, self.label_taxonomy = validate_label_definition(
            label_names, label_taxonomy, context=f"writer {path}"
        )
        if path.exists() and not overwrite:
            raise FileExistsError(f"Output already exists: {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path, self.config, self.created_by_version = path, config, created_by_version
        widths = {
            "num_label_classes": len(self.label_names),
            "num_graph_leads": len(config.graph_leads),
        }
        bulk_kw: dict[str, Any] = (
            {"compression": "lzf", "shuffle": True} if config.build.compression == "lzf" else {}
        )
        self._h5 = h5py.File(self.path, "w")
        for s in DATASET_SPECS:
            if s.kind == "exam_ptr":
                continue
            bulk = s.name in BULK_DATASETS
            rows = BULK_CHUNK_ROWS if bulk else _TABLE_CHUNK_ROWS
            tail = () if s.width_key is None else (widths[s.width_key],)
            chunks = (rows,) if not tail else (rows, max(tail[0], 1))
            self._h5.create_dataset(
                s.name,
                (0, *tail),
                maxshape=(None, *tail),
                dtype=s.dtype,
                chunks=chunks,
                **(bulk_kw if bulk else {}),
            )
        self._ptrs: dict[str, list[np.ndarray]] = {"beat": [], "graph": [], "node": []}
        self._pending: dict[str, list[np.ndarray]] = {}
        self._pending_graphs = self.n_graphs = self.n_nodes = self.n_edges = 0
        self._seen_exam_ids: set[str] = set()

    def append(self, tables: dict[str, np.ndarray], ptr_counts: dict[str, np.ndarray]) -> None:
        exam_ids = tables["exam_id"]
        for eid in exam_ids.tolist():
            if eid in self._seen_exam_ids:
                raise ValueError(f"Duplicate exam_id={eid!r} in writer")
            self._seen_exam_ids.add(eid)
        for name, arr in tables.items():
            self._pending.setdefault(name, []).append(arr)
        for kind, arr in ptr_counts.items():
            self._ptrs[kind].append(arr)
        self.n_edges += int(np.sum(tables["exam_n_edges"], dtype=np.int64))
        self._pending_graphs += max(int(np.sum(ptr_counts["graph"], dtype=np.int64)), exam_ids.size)
        if self._pending_graphs >= _FLUSH_GRAPHS:
            self._flush()

    def _flush(self) -> None:
        for name, parts in self._pending.items():
            rows, ds = np.concatenate(parts), self._h5[name]
            start = ds.shape[0]
            ds.resize((start + rows.shape[0], *ds.shape[1:]))
            ds[start:] = rows
        self._pending, self._pending_graphs = {}, 0

    def finalize(self) -> None:
        self._flush()
        for kind, parts in self._ptrs.items():
            counts = np.concatenate(parts) if parts else np.empty(0, dtype=np.int64)
            data = np.concatenate(([0], np.cumsum(counts, dtype=np.int64)))
            self._h5.create_dataset(f"exam_{kind}_ptr", data=data, dtype=np.int64)
        self.n_graphs = int(self._h5["graph_n_nodes"].shape[0])
        self.n_nodes = int(self._h5["node_t_sample"].shape[0])
        attrs = config_root_attrs(self.config) | {
            "created_by_version": self.created_by_version,
            "created_at": datetime.datetime.now(datetime.UTC).isoformat(),
            "target_nodes": self.config.node_reduction.vw_pip.target_nodes,
            "exam_label_taxonomy": self.label_taxonomy,
            "exam_label_names": list(self.label_names),
            "config_json": self.config.model_dump_json(),
            "n_beats_written": int(self._h5["beat_start"].shape[0]),
            "n_graphs_written": self.n_graphs,
            "n_nodes_written": self.n_nodes,
            "n_edges_written": self.n_edges,
            "n_exams_kept": int(self._h5["exam_id"].shape[0]),
        }
        self._h5.attrs.update(attrs)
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
