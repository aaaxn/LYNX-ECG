"""Compact node-only v2 PyTorch/PyG dataset with on-the-fly exact-integer Dual-NVG."""

from __future__ import annotations

import contextlib
import operator
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import torch
from numba import njit
from torch.utils.data import Dataset
from torch_geometric.data import Data

from config.train_models import AugmentConfig, SubgraphRepresentationConfig
from dataset.kernels import FEATURE_AMPLITUDE, FEATURE_DT_CONSECUTIVE, FEATURE_T_NORM_BEAT
from dataset.nvg_int import (
    build_dual_nvg_time_int_batch,
    build_nvg_time_int_batch,
    fill_compact_node_features_batch,
)
from dataset.schema import (
    active_lead_positions,
    beat_boundary_types,
    derive_edge_attrs,
    require_dataset_contract,
)
from dataset.vw_pip import MAX_COMPACT_NODES_PER_GRAPH
from training import ddp
from training.beat_timing import BEAT_FEATURE_NAMES, beat_timing
from training.packed_batch import PackedBatch

_COMPACT_FEATURE_CODES = {
    "amplitude": FEATURE_AMPLITUDE,
    "t_norm_beat": FEATURE_T_NORM_BEAT,
    "dt_consecutive": FEATURE_DT_CONSECUTIVE,
}


@dataclass(frozen=True)
class GraphIndexArrays:
    """In-memory index arrays shared across all ExamGraphDataset views over one HDF5 file."""

    edge_attr_names: list[str]
    sampling_rate: float
    num_exams: int
    num_classes: int
    exam_labels: np.ndarray
    exam_id: np.ndarray
    exam_to_graph_start: np.ndarray
    exam_to_graph_end: np.ndarray
    graph_leads: np.ndarray
    node_feature_names: tuple[str, ...]
    amplitude_quant_scale: float
    exam_beat_ptr: np.ndarray
    exam_node_ptr: np.ndarray
    exam_lead_mask: np.ndarray
    exam_lead_polarity: np.ndarray
    exam_n_edges: np.ndarray
    beat_start: np.ndarray
    beat_end: np.ndarray
    beat_rpeak: np.ndarray
    graph_n_nodes: np.ndarray

    @classmethod
    def from_hdf5(cls, h5_path: str | Path) -> GraphIndexArrays:
        h5_path = str(h5_path)
        with h5py.File(h5_path, "r") as f:
            require_dataset_contract(f, Path(h5_path))
            exam_beat_ptr = f["exam_beat_ptr"][:]
            exam_graph_ptr = f["exam_graph_ptr"][:]
            exam_node_ptr = f["exam_node_ptr"][:]
            for ptr_name, ptr_arr in (
                ("exam_beat_ptr", exam_beat_ptr),
                ("exam_graph_ptr", exam_graph_ptr),
                ("exam_node_ptr", exam_node_ptr),
            ):
                if np.any(np.diff(ptr_arr) <= 0):
                    bad = int(np.flatnonzero(np.diff(ptr_arr) <= 0)[0])
                    raise ValueError(
                        f"{h5_path}: {ptr_name} is not strictly increasing at exam {bad}"
                    )
            graph_n_nodes = f["graph_n_nodes"][:]
            if graph_n_nodes.size > 0:
                g_min = int(graph_n_nodes.min())
                g_max = int(graph_n_nodes.max())
                if g_min < 2 or g_max > MAX_COMPACT_NODES_PER_GRAPH:
                    raise ValueError(
                        f"{h5_path}: graph_n_nodes range [{g_min}, {g_max}] outside "
                        f"[2, {MAX_COMPACT_NODES_PER_GRAPH}]"
                    )
                if g_max <= 255:
                    graph_n_nodes = graph_n_nodes.astype(np.uint8, copy=False)
            return cls(
                edge_attr_names=[str(n) for n in f.attrs["edge_attr_names"]],
                sampling_rate=float(f.attrs["sampling_rate"]),
                num_exams=int(f["exam_id"].shape[0]),
                num_classes=int(f["exam_labels"].shape[1]),
                exam_labels=f["exam_labels"][:].astype(np.uint8),
                exam_id=f["exam_id"][:],
                exam_to_graph_start=exam_graph_ptr[:-1],
                exam_to_graph_end=exam_graph_ptr[1:],
                graph_leads=np.asarray(f.attrs["graph_leads"], dtype=np.int16),
                node_feature_names=tuple(str(n) for n in f.attrs["node_feature_names"]),
                amplitude_quant_scale=float(f.attrs["amplitude_quant_scale"]),
                exam_beat_ptr=exam_beat_ptr,
                exam_node_ptr=exam_node_ptr,
                exam_lead_mask=f["exam_lead_mask"][:],
                exam_lead_polarity=f["exam_lead_polarity"][:],
                exam_n_edges=f["exam_n_edges"][:],
                beat_start=f["beat_start"][:],
                beat_end=f["beat_end"][:],
                beat_rpeak=f["beat_rpeak"][:],
                graph_n_nodes=graph_n_nodes,
            )


class HierData(Data):
    def __inc__(self, key: str, value: Any, *args: Any, **kwargs: Any) -> Any:
        if key == "subgraph_node_batch":
            return int(self.subgraph_lead.size(0))
        if key == "subgraph_exam":
            return 1
        if key == "subgraph_lead":
            return 0
        return super().__inc__(key, value, *args, **kwargs)


@njit(cache=True)
def _compact_metadata(
    exams: np.ndarray,
    graph_at: np.ndarray,
    starts: np.ndarray,
    counts: np.ndarray,
    beat_ptr: np.ndarray,
    masks: np.ndarray,
    leads: np.ndarray,
    polarity: np.ndarray,
    beat_start: np.ndarray,
    beat_end: np.ndarray,
    peak: np.ndarray,
    dropped: np.ndarray,
    fs: float,
):
    """Expand lead-major beat metadata and per-beat timing features for a batch."""
    n = graph_at[-1]
    nodes = np.empty(n, np.int32)
    lead = np.empty(n, np.int16)
    spans = np.empty(n, np.int64)
    keep = np.empty(n, np.bool_)
    exam_graphs = np.empty(len(exams), np.int32)
    features = np.empty((n, len(BEAT_FEATURE_NAMES)), np.float32)
    offsets = np.empty(n, np.float32)
    rpeaks = np.empty(n, np.float32)
    kept = 0
    longest = 0
    for k in range(len(exams)):
        exam = exams[k]
        first = beat_ptr[exam]
        size = beat_ptr[exam + 1] - first
        longest = max(longest, size)
        base = graph_at[k]
        g = base
        before = kept
        for pos in range(leads.size):
            if not (masks[exam] & (1 << pos)):
                continue
            active = not (dropped[k] & (1 << pos))
            for b in range(size):
                j = first + b
                nodes[g] = counts[starts[k] + g - base]
                lead[g] = leads[pos]
                spans[g] = np.int64(beat_end[j]) - np.int64(beat_start[j])
                keep[g] = active
                if active:
                    kept += 1
                if g == base + b:
                    r = peak[j] / fs
                    start = beat_start[j] / fs
                    prev = r - peak[j - 1] / fs if b else 0.0
                    nxt = peak[j + 1] / fs - r if b + 1 < size else 0.0
                    present = int(prev > 0) + int(nxt > 0)
                    mean = (prev + nxt) / max(1, present)
                    offsets[g] = np.float32(r - start)
                    rpeaks[g] = np.float32(r)
                    features[g, 0] = prev
                    features[g, 1] = nxt
                    features[g, 2] = beat_end[j] / fs - start + 1.0 / fs
                    features[g, 3] = np.log(nxt / prev) if present == 2 else 0.0
                    features[g, 4] = 60.0 / max(mean, 1e-3) / 100.0 if present else 0.0
                    features[g, 5] = r / 10.0
                    features[g, 6] = b == 0 and size > 1
                    features[g, 7] = b == size - 1 and size > 1
                    features[g, 8] = size == 1
                    features[g, 10] = np.log(max(np.float64(spans[g] + 1), 1.0))
                else:
                    offsets[g] = offsets[base + b]
                    rpeaks[g] = rpeaks[base + b]
                    for col in range(len(BEAT_FEATURE_NAMES)):
                        features[g, col] = features[base + b, col]
                features[g, 9] = polarity[exam, pos]
                g += 1
        exam_graphs[k] = kept - before
    return nodes, lead, spans, keep, exam_graphs, longest, features, offsets, rpeaks


@njit(cache=True)
def _valid_compact_times(t: np.ndarray, ptr: np.ndarray, spans: np.ndarray) -> bool:
    for g in range(len(spans)):
        lo, hi = ptr[g], ptr[g + 1]
        if t[hi - 1] > spans[g]:
            return False
        for i in range(lo + 1, hi):
            if t[i] <= t[i - 1]:
                return False
    return True


@njit(cache=True)
def _relative_times(t: np.ndarray, ptr: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    relative = np.empty_like(t)
    for g in range(len(offsets)):
        for i in range(ptr[g], ptr[g + 1]):
            relative[i] = t[i] - offsets[g]
    return relative


def _read_compact_nodes(
    dataset: h5py.Dataset, lo: np.ndarray, hi: np.ndarray, at: np.ndarray, dtype: type
) -> np.ndarray:
    """Merge contiguous HDF5 reads without reordering sampler positions."""
    out = np.empty(at[-1], dtype=dtype)
    if np.any(lo < 0) or np.any(hi <= lo) or np.any(hi > dataset.size):
        for i in range(len(lo)):
            dataset.read_direct(out, np.s_[lo[i] : hi[i]], np.s_[at[i] : at[i + 1]])
        return out
    starts = np.r_[0, np.flatnonzero(hi[:-1] != lo[1:]) + 1]
    ends = np.r_[starts[1:], len(lo)]
    for i, j in zip(starts, ends, strict=True):
        out[at[i] : at[j]] = dataset[lo[i] : hi[j - 1]]
    return out


def _temporal_chain_edges(local_node_ptr: np.ndarray) -> np.ndarray:
    num_nodes = int(local_node_ptr[-1])
    if num_nodes <= 1:
        return np.empty((2, 0), dtype=np.int64)
    src = np.arange(num_nodes - 1, dtype=np.int64)
    boundaries = local_node_ptr[1:-1] - 1
    valid = boundaries[(boundaries >= 0) & (boundaries < src.size)]
    if valid.size:
        keep = np.ones(src.size, dtype=bool)
        keep[valid] = False
        src = src[keep]
    edges = np.empty((2, src.size), dtype=np.int64)
    edges[0] = src
    np.add(src, 1, out=edges[1])
    return edges


def check_compact_kernel_bounds(
    t_u16: np.ndarray,
    y_i16: np.ndarray,
    node_ptr: np.ndarray,
    beat_span_samples: np.ndarray,
) -> None:
    if t_u16.ndim != 1 or y_i16.ndim != 1 or t_u16.size != y_i16.size:
        raise ValueError(f"compact_nodes_v2 node arrays mismatch: t={t_u16.shape}, y={y_i16.shape}")
    if node_ptr.ndim != 1 or node_ptr.size < 2:
        raise ValueError(f"compact_nodes_v2 invalid node_ptr shape {node_ptr.shape}")
    if beat_span_samples.size != node_ptr.size - 1:
        raise ValueError(
            f"compact_nodes_v2 beat_span_samples ({beat_span_samples.size}) disagrees "
            f"with graph count ({node_ptr.size - 1})"
        )
    if int(node_ptr[0]) != 0 or int(node_ptr[-1]) != t_u16.size:
        raise ValueError(
            f"compact_nodes_v2 node_ptr endpoints [{int(node_ptr[0])}, {int(node_ptr[-1])}] "
            f"disagree with node slice length {t_u16.size}"
        )
    node_counts = np.diff(node_ptr)
    if np.any(node_counts < 2) or np.any(node_counts > MAX_COMPACT_NODES_PER_GRAPH):
        raise ValueError(
            f"compact_nodes_v2 graph node count outside [2, {MAX_COMPACT_NODES_PER_GRAPH}]"
        )


def validate_compact_nodes(
    t_u16: np.ndarray,
    local_node_ptr: np.ndarray,
    beat_span_samples: np.ndarray,
) -> None:
    if t_u16.ndim != 1 or local_node_ptr.ndim != 1 or local_node_ptr.size < 2:
        raise ValueError("compact_nodes_v2 malformed node or pointer array")
    if int(local_node_ptr[0]) != 0 or int(local_node_ptr[-1]) != t_u16.size:
        raise ValueError(
            f"compact_nodes_v2 node_ptr [{int(local_node_ptr[0])}, {int(local_node_ptr[-1])}] "
            f"does not match t_u16 length {t_u16.size}"
        )
    if beat_span_samples.size != local_node_ptr.size - 1:
        raise ValueError("compact_nodes_v2 beat_span_samples length mismatch")
    node_counts = np.diff(local_node_ptr)
    if np.any(node_counts < 2) or np.any(node_counts > MAX_COMPACT_NODES_PER_GRAPH):
        raise ValueError(
            f"compact_nodes_v2 graph node count outside [2, {MAX_COMPACT_NODES_PER_GRAPH}]"
        )
    max_t = np.repeat(beat_span_samples, node_counts)
    if np.any(t_u16.astype(np.int64) > max_t):
        raise ValueError("compact_nodes_v2 node_t_sample exceeds beat span")
    if t_u16.size > 1:
        within = np.ones(t_u16.size - 1, dtype=bool)
        within[local_node_ptr[1:-1] - 1] = False
        if np.any((t_u16[1:].astype(np.int64) <= t_u16[:-1].astype(np.int64)) & within):
            raise ValueError("compact_nodes_v2 node_t_sample is not strictly increasing")


class ExamGraphDataset(Dataset):
    """HDF5-backed per-exam dataset over ``compact_nodes_v2`` files."""

    def __init__(
        self,
        h5_path: str | Path,
        exam_indices: np.ndarray | list[int],
        num_leads: int = 12,
        *,
        arrays: GraphIndexArrays | None = None,
        subgraph_representation: SubgraphRepresentationConfig | None = None,
        augment: AugmentConfig | None = None,
    ) -> None:
        super().__init__()
        self.augment = augment
        self._rng: np.random.Generator | None = None
        self._rng_pid: int | None = os.getpid()
        self._rank = ddp.rank()
        self.h5_path = str(h5_path)
        self.exam_indices = np.asarray(exam_indices, dtype=np.int64)
        self.num_leads = int(num_leads)
        self.subgraph_representation = (
            subgraph_representation
            if subgraph_representation is not None
            else SubgraphRepresentationConfig()
        )
        self._h5: h5py.File | None = None
        self._h5_pid: int | None = None
        self._datasets: dict[str, h5py.Dataset] | None = None
        self._validated_items = (
            torch.zeros(self.exam_indices.size, dtype=torch.bool).share_memory_().numpy()
        )

        if arrays is None:
            arrays = GraphIndexArrays.from_hdf5(self.h5_path)
        self._arrays = arrays
        self._feature_codes = np.array(
            [_COMPACT_FEATURE_CODES[name] for name in arrays.node_feature_names],
            dtype=np.int64,
        )
        self.edge_attr_names = arrays.edge_attr_names
        if augment is not None and not self.packed:
            raise ValueError("augment needs a packed visibility dataset with derived edges")
        self.num_exams = arrays.num_exams
        self.num_classes = arrays.num_classes
        self.exam_id = arrays.exam_id
        self.exam_to_graph_start = arrays.exam_to_graph_start
        self.exam_to_graph_end = arrays.exam_to_graph_end

        if arrays.graph_leads.size > 0:
            lead_min = int(arrays.graph_leads.min())
            lead_max = int(arrays.graph_leads.max())
            if lead_min < 0 or lead_max >= self.num_leads:
                raise ValueError(
                    f"{self.h5_path}: graph_leads values span [{lead_min}, {lead_max}] but "
                    f"num_leads={self.num_leads} expects [0, {self.num_leads})."
                )
        if self.exam_indices.size == 0:
            raise ValueError("exam_indices is empty")
        if self.exam_indices.min() < 0 or self.exam_indices.max() >= self.num_exams:
            raise ValueError(
                f"exam_indices out of range [0, {self.num_exams}): "
                f"got [{self.exam_indices.min()}, {self.exam_indices.max()}]"
            )

    @property
    def h5(self) -> h5py.File:
        pid = os.getpid()
        if self._h5 is not None and self._h5_pid != pid:
            # Release inherited references before reopening so HDF5 cannot reuse stale state
            # and a failed open never leaves parent handles attached; also reset child RNG.
            self._datasets = None
            self._h5 = None
            self._h5_pid = None
            self._rng = None
            self._rng_pid = None
        if self._h5 is None:
            h5_file = h5py.File(
                self.h5_path,
                "r",
                rdcc_nbytes=64 * 1024 * 1024,
                rdcc_nslots=100_003,
            )
            try:
                datasets = {
                    "node_t_sample": h5_file["node_t_sample"],
                    "node_y_q": h5_file["node_y_q"],
                }
            except Exception:
                h5_file.close()
                raise
            self._h5 = h5_file
            self._h5_pid = pid
            self._datasets = datasets
        return self._h5

    @property
    def datasets(self) -> dict[str, h5py.Dataset]:
        if self._datasets is None or self._h5_pid != os.getpid():
            _ = self.h5
        assert self._datasets is not None
        return self._datasets

    @property
    def rng(self) -> np.random.Generator:
        pid = os.getpid()
        if self._rng is None or (self._rng_pid is not None and self._rng_pid != pid):
            self._rng = np.random.default_rng([torch.initial_seed(), self._rank])
        self._rng_pid = pid
        return self._rng

    def close(self) -> None:
        if self._h5 is not None:
            if self._h5_pid == os.getpid():
                self._h5.close()
            self._h5 = None
            self._h5_pid = None
            self._datasets = None

    def __del__(self) -> None:
        if getattr(self, "_h5", None) is not None and os is not None and contextlib is not None:
            with contextlib.suppress(Exception):
                self.close()

    def __len__(self) -> int:
        return int(self.exam_indices.size)

    @property
    def labels(self) -> np.ndarray:
        return self._arrays.exam_labels[self.exam_indices]

    @property
    def packed(self) -> bool:
        rep = self.subgraph_representation
        return (
            rep.adjacency in ("dual_visibility", "upper_visibility")
            and rep.edge_attributes == "derived"
            and set(self.edge_attr_names) <= {"delta_t", "delta_y"}
        )

    def effective_edges_per_exam(self) -> np.ndarray:
        """Per-exam edge counts (stored upper-NVG count for visibility modes; exact Dual-NVG runs in ``efficiency_eval``)."""
        if self.subgraph_representation.adjacency in ("dual_visibility", "upper_visibility"):
            return self._arrays.exam_n_edges.astype(np.int64)
        graph_edges = np.maximum(self._arrays.graph_n_nodes.astype(np.int64) - 1, 0)
        prefix = np.empty(graph_edges.size + 1, dtype=np.int64)
        prefix[0] = 0
        np.cumsum(graph_edges, dtype=np.int64, out=prefix[1:])
        return prefix[self.exam_to_graph_end] - prefix[self.exam_to_graph_start]

    def expand_exam_meta(
        self, exam_idx: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray]]:
        arr = self._arrays
        g_start = int(self.exam_to_graph_start[exam_idx])
        g_end = int(self.exam_to_graph_end[exam_idx])
        b_start = int(arr.exam_beat_ptr[exam_idx])
        b_end = int(arr.exam_beat_ptr[exam_idx + 1])
        n_beats = b_end - b_start
        pos = active_lead_positions(int(arr.exam_lead_mask[exam_idx]), int(arr.graph_leads.size))
        n_active = int(pos.size)
        if (g_end - g_start) != n_active * n_beats:
            raise RuntimeError(
                f"Compact exam {exam_idx} graph count {g_end - g_start} disagrees with "
                f"{n_active} active leads x {n_beats} beats"
            )
        graph_lead = np.repeat(arr.graph_leads[pos].astype(np.int64), n_beats)
        graph_nodes = arr.graph_n_nodes[g_start:g_end].astype(np.int64)
        beat_s = arr.beat_start[b_start:b_end].astype(np.int64)
        beat_e = arr.beat_end[b_start:b_end].astype(np.int64)
        beat_r = arr.beat_rpeak[b_start:b_end].astype(np.int64)
        beat_spans = beat_e - beat_s
        beat_span_samples = np.tile(beat_spans, n_active)
        fields = {
            "graph_r_peak_sample": np.tile(beat_r, n_active),
            "graph_start_sample": np.tile(beat_s, n_active),
            "graph_end_sample": np.tile(beat_e, n_active),
            "graph_boundary_type": np.tile(beat_boundary_types(n_beats), n_active),
            "graph_rpeak_polarity": np.repeat(arr.exam_lead_polarity[exam_idx, pos], n_beats),
            "graph_original_num_nodes": np.tile(beat_spans + 1, n_active),
        }
        return graph_lead, graph_nodes, beat_span_samples, fields

    def __getitem__(self, idx: int) -> HierData:
        item_idx = operator.index(idx)
        if item_idx < 0:
            item_idx += len(self)
        if item_idx < 0 or item_idx >= len(self):
            raise IndexError(f"dataset index out of range: {idx}")
        exam_idx = int(self.exam_indices[item_idx])
        validate = not bool(self._validated_items[item_idx])
        arr = self._arrays

        g_start = int(self.exam_to_graph_start[exam_idx])
        g_end = int(self.exam_to_graph_end[exam_idx])
        num_subgraphs = g_end - g_start
        if num_subgraphs == 0:
            raise RuntimeError(f"Exam {exam_idx} (id={self.exam_id[exam_idx]!r}) has no subgraphs")

        graph_lead, node_counts, beat_span_samples, fields = self.expand_exam_meta(exam_idx)
        n_start = int(arr.exam_node_ptr[exam_idx])
        n_end = int(arr.exam_node_ptr[exam_idx + 1])
        t_u16 = np.asarray(self.datasets["node_t_sample"][n_start:n_end], dtype=np.uint16)
        y_i16 = np.asarray(self.datasets["node_y_q"][n_start:n_end], dtype=np.int16)

        local_node_ptr = np.empty(num_subgraphs + 1, dtype=np.int64)
        local_node_ptr[0] = 0
        np.cumsum(node_counts, dtype=np.int64, out=local_node_ptr[1:])
        check_compact_kernel_bounds(t_u16, y_i16, local_node_ptr, beat_span_samples)
        if validate:
            validate_compact_nodes(t_u16, local_node_ptr, beat_span_samples)

        node_x, node_t = fill_compact_node_features_batch(
            t_u16,
            y_i16,
            local_node_ptr,
            beat_span_samples,
            arr.sampling_rate,
            arr.amplitude_quant_scale,
            self._feature_codes,
        )

        adj = self.subgraph_representation.adjacency
        if adj == "temporal_chain":
            edge_index = _temporal_chain_edges(local_node_ptr)
        else:
            builder = (
                build_dual_nvg_time_int_batch
                if adj == "dual_visibility"
                else build_nvg_time_int_batch
            )
            edge_local_i16, edge_counts = builder(t_u16, y_i16, local_node_ptr)
            edge_offsets = np.repeat(local_node_ptr[:-1], edge_counts)
            edge_index = edge_local_i16.astype(np.int64) + edge_offsets[None, :]

        if self.subgraph_representation.edge_attributes == "derived":
            edge_attr = derive_edge_attrs(edge_index, node_t, node_x, self.edge_attr_names)
        else:
            if len(self.edge_attr_names) != 2:
                raise ValueError(
                    "subgraph_representation.edge_attributes='zero' requires 2 edge attributes"
                )
            edge_attr = np.zeros((edge_index.shape[1], 2), dtype=np.float32)

        if validate:
            self._validated_items[item_idx] = True

        node_rpeak_t, beat_feat, beat_rpeak_t = beat_timing(
            graph_lead, fields, node_counts, node_t, arr.sampling_rate
        )
        subgraph_node_batch = np.repeat(np.arange(num_subgraphs, dtype=np.int64), node_counts)

        return HierData(
            x=torch.from_numpy(np.ascontiguousarray(node_x)).float(),
            edge_index=torch.from_numpy(np.ascontiguousarray(edge_index)).long(),
            edge_attr=torch.from_numpy(np.ascontiguousarray(edge_attr)).float(),
            subgraph_node_batch=torch.from_numpy(subgraph_node_batch).long(),
            subgraph_lead=torch.from_numpy(graph_lead).long(),
            subgraph_exam=torch.zeros(num_subgraphs, dtype=torch.long),
            y=torch.from_numpy(arr.exam_labels[exam_idx].astype(np.float32)),
            node_rpeak_t=torch.from_numpy(node_rpeak_t),
            beat_feat=torch.from_numpy(beat_feat),
            beat_rpeak_t=torch.from_numpy(beat_rpeak_t),
        )

    def __getitems__(self, indices: list[int]) -> PackedBatch | list[HierData]:
        if not self.packed:
            return [self[i] for i in indices]
        dsets = self.datasets
        arr = self._arrays
        items = np.asarray(indices, dtype=np.int64)
        exams = self.exam_indices[items]
        if not exams.size:
            raise ValueError("compact_nodes_v2 cannot build an empty batch")
        g_start = self.exam_to_graph_start[exams]
        g_end = self.exam_to_graph_end[exams]
        if np.any(g_end == g_start):
            bad = int(exams[np.flatnonzero(g_end == g_start)[0]])
            raise RuntimeError(f"Exam {bad} (id={self.exam_id[bad]!r}) has no subgraphs")

        n_lo = arr.exam_node_ptr[exams]
        n_hi = arr.exam_node_ptr[exams + 1]
        node_at = np.r_[0, np.cumsum(n_hi - n_lo, dtype=np.int64)]
        graph_at = np.r_[0, np.cumsum(g_end - g_start, dtype=np.int64)]
        b_lo, b_hi = arr.exam_beat_ptr[exams], arr.exam_beat_ptr[exams + 1]
        masks = arr.exam_lead_mask[exams] & ((1 << arr.graph_leads.size) - 1)
        mismatch = (g_end - g_start) != np.bitwise_count(masks) * (b_hi - b_lo)
        if mismatch.any():
            self.expand_exam_meta(int(exams[np.flatnonzero(mismatch)[0]]))
        if (
            np.any(g_start < 0)
            or np.any(g_end > arr.graph_n_nodes.size)
            or np.any(b_lo < 0)
            or np.any(b_hi > min(arr.beat_start.size, arr.beat_end.size, arr.beat_rpeak.size))
            or np.any(b_hi <= b_lo)
        ):
            raise ValueError("compact_nodes_v2 invalid exam bounds")

        t_u16 = _read_compact_nodes(dsets["node_t_sample"], n_lo, n_hi, node_at, np.uint16)
        y_i16 = _read_compact_nodes(dsets["node_y_q"], n_lo, n_hi, node_at, np.int16)
        dropped = np.zeros(len(exams), dtype=np.uint16)
        if self.augment is not None and self.augment.lead_dropout_p > 0:
            positions = np.argsort(arr.graph_leads)
            lead_bits = 1 << positions
            for k, mask in enumerate(masks):
                active = lead_bits[(mask & lead_bits) != 0]
                if active.size < 2 or self.rng.random() >= self.augment.lead_dropout_p:
                    continue
                count = min(
                    int(self.rng.integers(1, self.augment.lead_dropout_max + 1)), active.size - 1
                )
                dropped[k] = self.rng.choice(active, size=count, replace=False).sum()

        (
            graph_nodes,
            graph_lead,
            spans,
            keep,
            exam_graphs,
            max_lead_beats,
            features,
            offsets,
            rpeaks,
        ) = _compact_metadata(
            exams,
            graph_at,
            g_start,
            arr.graph_n_nodes,
            arr.exam_beat_ptr,
            arr.exam_lead_mask,
            arr.graph_leads,
            arr.exam_lead_polarity,
            arr.beat_start,
            arr.beat_end,
            arr.beat_rpeak,
            dropped,
            arr.sampling_rate,
        )
        ptr = np.r_[0, np.cumsum(graph_nodes, dtype=np.int64)]
        validate = ~self._validated_items[items]
        if validate.any():
            if (
                np.any(ptr[graph_at] != node_at)
                or graph_nodes.min() < 2
                or graph_nodes.max() > MAX_COMPACT_NODES_PER_GRAPH
                or not _valid_compact_times(t_u16, ptr, spans)
            ):
                for k in np.flatnonzero(validate):
                    lo, hi = graph_at[k], graph_at[k + 1]
                    validate_compact_nodes(
                        t_u16[node_at[k] : node_at[k + 1]],
                        ptr[lo : hi + 1] - ptr[lo],
                        spans[lo:hi],
                    )
            self._validated_items[items] = True
        check_compact_kernel_bounds(t_u16, y_i16, ptr, spans)
        if not keep.all():
            node_keep = np.repeat(keep, graph_nodes)
            t_u16, y_i16 = t_u16[node_keep], y_i16[node_keep]
            graph_nodes, graph_lead = graph_nodes[keep], graph_lead[keep]
            spans = spans[keep]
            ptr = np.r_[0, np.cumsum(graph_nodes, dtype=np.int64)]
            features, offsets, rpeaks = features[keep], offsets[keep], rpeaks[keep]

        node_x, node_t = fill_compact_node_features_batch(
            t_u16,
            y_i16,
            ptr,
            spans,
            arr.sampling_rate,
            arr.amplitude_quant_scale,
            self._feature_codes,
        )
        build = (
            build_dual_nvg_time_int_batch
            if self.subgraph_representation.adjacency == "dual_visibility"
            else build_nvg_time_int_batch
        )
        edge_index, graph_edges = build(t_u16, y_i16, ptr)
        if self.augment is not None:
            self._jitter_amplitude(node_x, graph_nodes, exam_graphs)

        return PackedBatch(
            x=torch.from_numpy(node_x),
            node_t=torch.from_numpy(node_t),
            edge_index=torch.from_numpy(edge_index),
            graph_nodes=torch.from_numpy(graph_nodes),
            graph_edges=torch.from_numpy(graph_edges),
            graph_lead=torch.from_numpy(graph_lead),
            exam_graphs=torch.from_numpy(exam_graphs),
            y=torch.from_numpy(arr.exam_labels[exams].astype(np.float32).reshape(-1)),
            node_rpeak_t=torch.from_numpy(_relative_times(node_t, ptr, offsets)),
            beat_feat=torch.from_numpy(features),
            beat_rpeak_t=torch.from_numpy(rpeaks),
            edge_attr_names=tuple(self.edge_attr_names),
            max_lead_beats=max_lead_beats,
            max_beat_nodes=int(graph_nodes.max()),
        )

    def _jitter_amplitude(
        self,
        node_x: np.ndarray,
        graph_nodes: np.ndarray,
        exam_graphs: np.ndarray,
    ) -> None:
        assert self.augment is not None
        if self.augment.amplitude_scale is not None:
            lo, hi = self.augment.amplitude_scale
            scale = self.rng.uniform(lo, hi, size=exam_graphs.size).astype(np.float32)
            node_x[:, 0] *= np.repeat(np.repeat(scale, exam_graphs), graph_nodes)
        if self.augment.amplitude_noise_std > 0:
            noise = self.rng.normal(0.0, self.augment.amplitude_noise_std, size=node_x.shape[0])
            node_x[:, 0] += noise.astype(np.float32)

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_h5"] = None
        state["_h5_pid"] = None
        state["_datasets"] = None
        state["_rng"] = None
        state["_rng_pid"] = None
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
