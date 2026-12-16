"""PyG Dataset over the current HDF5 contract with supergraph synthesis.

Each ``__getitem__(idx)`` returns one ``HierData`` per exam:

- ``x``, ``edge_index``, ``edge_attr``: all subgraphs of the exam, batched by
  PyG's CSR layout and rebased so ``edge_index`` indexes into the exam-local
  ``x`` block (not the per-subgraph local 0..K-1 the HDF5 stores).
- ``subgraph_node_batch``: ``[N]`` subgraph membership per node.
- ``super_edge_index``, ``super_edge_step``: synthesized per-(exam, lead) chain;
  signed bidirectional edges (``+1`` forward, ``-1`` reverse).
- ``subgraph_lead``: ``[S]`` lead id per subgraph in ``[0, num_leads)``.
- ``subgraph_exam``: ``[S]`` zero vector (one exam per Data; PyG Batch offsets it).
- ``y``: ``[num_classes]`` multi-hot float labels.
"""

from __future__ import annotations

import operator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset
from torch_geometric.data import Data

from config.train_models import AugmentConfig, SubgraphRepresentationConfig
from dataset.kernels import FEATURE_AMPLITUDE, FEATURE_DT_CONSECUTIVE, FEATURE_T_NORM_BEAT
from dataset.schema import (
    graph_exam_boundaries,
    is_compact_v2_file,
    require_dataset_contract,
)
from dataset.vw_pip import MAX_COMPACT_NODES_PER_GRAPH
from training import compact_dataset, ddp
from training.beat_timing import BEAT_FEATURE_NAMES, BEAT_TIMING_FIELDS, beat_timing
from training.packed_batch import PackedBatch
from training.subgraph_representation import (
    materialize_subgraph_representation,
    validate_stored_graphs,
)

_COMPACT_FEATURE_CODES = {
    "amplitude": FEATURE_AMPLITUDE,
    "t_norm_beat": FEATURE_T_NORM_BEAT,
    "dt_consecutive": FEATURE_DT_CONSECUTIVE,
}


@dataclass(frozen=True)
class GraphIndexArrays:
    """Per-HDF5 arrays shared by all ExamGraphDataset views over one file.

    All fields are read-only.
    """

    edge_attr_names: list[str]
    sampling_rate: float
    num_exams: int
    num_classes: int
    exam_labels: np.ndarray
    exam_id: np.ndarray
    exam_to_graph_start: np.ndarray
    exam_to_graph_end: np.ndarray
    graph_lead: np.ndarray
    graph_beat_index: np.ndarray
    graph_node_ptr: np.ndarray
    graph_edge_ptr: np.ndarray
    beat_fields: dict[str, np.ndarray] | None = None
    compact_v2: bool = False
    graph_leads: np.ndarray | None = None
    node_feature_names: tuple[str, ...] = ("amplitude", "t_norm_beat")
    amplitude_quant_scale: float = 1.0
    exam_beat_ptr: np.ndarray | None = None
    exam_node_ptr: np.ndarray | None = None
    exam_lead_mask: np.ndarray | None = None
    exam_lead_polarity: np.ndarray | None = None
    exam_n_edges: np.ndarray | None = None
    beat_start: np.ndarray | None = None
    beat_end: np.ndarray | None = None
    beat_rpeak: np.ndarray | None = None
    graph_n_nodes: np.ndarray | None = None

    @classmethod
    def from_hdf5(cls, h5_path: str | Path, *, beat_timing: bool = False) -> GraphIndexArrays:
        """Read the index arrays. With ``beat_timing``, also read the stored beat
        fields into memory, each in the smallest integer type that holds its values.
        """
        h5_path = str(h5_path)
        with h5py.File(h5_path, "r") as f:
            require_dataset_contract(f, Path(h5_path))
            num_exams = int(f["exam_id"].shape[0])
            if is_compact_v2_file(f):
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
                    num_exams=num_exams,
                    num_classes=int(f["exam_labels"].shape[1]),
                    exam_labels=f["exam_labels"][:].astype(np.uint8),
                    exam_id=f["exam_id"][:],
                    exam_to_graph_start=exam_graph_ptr[:-1],
                    exam_to_graph_end=exam_graph_ptr[1:],
                    graph_lead=np.empty(0, dtype=np.int16),
                    graph_beat_index=np.empty(0, dtype=np.int64),
                    graph_node_ptr=np.empty(0, dtype=np.int64),
                    graph_edge_ptr=np.empty(0, dtype=np.int64),
                    beat_fields=None,
                    compact_v2=True,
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
            exam_to_graph_start, exam_to_graph_end = graph_exam_boundaries(
                f["graph_exam_index"], num_exams
            )
            return cls(
                edge_attr_names=[str(n) for n in f.attrs["edge_attr_names"]],
                sampling_rate=float(f.attrs["sampling_rate"]),
                num_exams=num_exams,
                num_classes=int(f["exam_labels"].shape[1]),
                exam_labels=f["exam_labels"][:].astype(np.uint8),
                exam_id=f["exam_id"][:],
                exam_to_graph_start=exam_to_graph_start,
                exam_to_graph_end=exam_to_graph_end,
                graph_lead=f["graph_lead"][:],
                graph_beat_index=f["graph_beat_index"][:],
                graph_node_ptr=f["graph_node_ptr"][:],
                graph_edge_ptr=f["graph_edge_ptr"][:],
                beat_fields=(
                    {name: _narrow(f[name][:]) for name in BEAT_TIMING_FIELDS}
                    if beat_timing
                    else None
                ),
            )


def _narrow(values: np.ndarray) -> np.ndarray:
    """The integer array in the smallest signed type that holds all its values."""
    if values.size == 0:
        return values
    lo, hi = int(values.min()), int(values.max())
    dtype = next(
        t
        for t in (np.int8, np.int16, np.int32, np.int64)
        if np.iinfo(t).min <= lo <= hi <= np.iinfo(t).max
    )
    return values.astype(dtype, copy=False)


class HierData(Data):
    def __inc__(self, key: str, value: Any, *args: Any, **kwargs: Any) -> Any:
        if key == "super_edge_index":
            return int(self.subgraph_lead.size(0))
        if key == "subgraph_node_batch":
            return int(self.subgraph_lead.size(0))
        if key == "subgraph_exam":
            return 1
        if key == "subgraph_lead":
            return 0
        if key == "subgraph_beat":
            return 0
        return super().__inc__(key, value, *args, **kwargs)


def _build_super_edges(
    graph_lead: np.ndarray, graph_beat: np.ndarray, *, validate: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    if graph_lead.size <= 1:
        return np.empty((2, 0), dtype=np.int64), np.empty((0,), dtype=np.int64)

    same_lead = graph_lead[:-1] == graph_lead[1:]
    if validate and not np.all(np.diff(graph_beat)[same_lead] > 0):
        bad = int(np.flatnonzero(same_lead & (np.diff(graph_beat) <= 0))[0])
        raise ValueError(
            f"graph_beat_index not monotonic for lead {int(graph_lead[bad])}; "
            "the schema contract requires sort by (exam, lead, beat)."
        )

    forward_src = np.flatnonzero(same_lead).astype(np.int64)
    if forward_src.size == 0:
        return np.empty((2, 0), dtype=np.int64), np.empty((0,), dtype=np.int64)

    forward_dst = forward_src + 1
    edge_index = np.empty((2, forward_src.size * 2), dtype=np.int64)
    edge_index[:, 0::2] = np.stack([forward_src, forward_dst], axis=0)
    edge_index[:, 1::2] = np.stack([forward_dst, forward_src], axis=0)
    step = np.empty(forward_src.size * 2, dtype=np.int64)
    step[0::2] = 1
    step[1::2] = -1
    return edge_index, step


class ExamGraphDataset(Dataset):
    """HDF5-backed per-exam dataset with supergraph synthesis.

    The HDF5 file is opened lazily per worker so DataLoader with
    ``num_workers > 0`` works correctly (h5py file handles are not safe to share
    across processes). Each served exam validates its stored graph edges and
    beat ordering once per dataset object.

    Args:
        h5_path: path to an HDF5 satisfying the current dataset contract.
        exam_indices: indices in ``[0, num_exams)`` to expose.
        num_leads: total leads in the dataset (used by the model embedding).
            Validated here against the full ``graph_lead`` array.
        arrays: pre-built :class:`GraphIndexArrays` for this HDF5 file. When
            ``None`` (default), one is constructed automatically.
        subgraph_representation: immutable load-time topology/edge-attribute
            policy. The default is the historical stored visibility adjacency
            with endpoint-derived attributes. Temporal chains are constructed
            independently inside each beat graph before any common
            symmetrization.
        beat_timing: give each exam ``node_rpeak_t``, ``beat_feat`` and ``beat_rpeak_t``
            from the stored beat fields (:mod:`training.beat_timing`).
        augment: train-only load-time augmentation. It needs a packed dataset.
        symmetrize_edges: per-beat visibility-graph edges are stored directed
            (``src < dst``, enforced at build time by
            :func:`dataset.graph_ops.build_visibility_graph`). When ``True``,
            ``__getitem__`` appends the reverse of every subgraph edge (with
            negated ``delta_t`` / ``delta_y``), making subgraph message passing
            undirected like the supergraph. Defaults to ``False``.
    """

    def __init__(
        self,
        h5_path: str | Path,
        exam_indices: np.ndarray | list[int],
        num_leads: int = 12,
        *,
        arrays: GraphIndexArrays | None = None,
        symmetrize_edges: bool = False,
        subgraph_representation: SubgraphRepresentationConfig | None = None,
        beat_timing: bool = False,
        augment: AugmentConfig | None = None,
    ) -> None:
        super().__init__()
        self.beat_timing = bool(beat_timing)
        self.augment = augment
        self._rng: np.random.Generator | None = None
        self._rank = ddp.rank()
        self.h5_path = str(h5_path)
        self.exam_indices = np.asarray(exam_indices, dtype=np.int64)
        self.num_leads = int(num_leads)
        self.symmetrize_edges = bool(symmetrize_edges)
        self.subgraph_representation = (
            subgraph_representation
            if subgraph_representation is not None
            else SubgraphRepresentationConfig()
        )
        self._h5: h5py.File | None = None
        self._datasets: dict[str, h5py.Dataset] | None = None
        self._validated_items = (
            torch.zeros(self.exam_indices.size, dtype=torch.bool).share_memory_().numpy()
        )

        if arrays is None:
            arrays = GraphIndexArrays.from_hdf5(self.h5_path, beat_timing=self.beat_timing)
        if self.beat_timing and not arrays.compact_v2 and arrays.beat_fields is None:
            raise ValueError("beat_timing needs GraphIndexArrays read with beat_timing=True")
        self._arrays = arrays
        self._compact_v2 = arrays.compact_v2
        self._compact_feature_codes = (
            np.array(
                [_COMPACT_FEATURE_CODES[name] for name in arrays.node_feature_names],
                dtype=np.int64,
            )
            if self._compact_v2
            else None
        )
        self.edge_attr_names = arrays.edge_attr_names
        if augment is not None and not self.packed:
            raise ValueError("augment needs a packed dataset (stored visibility, derived edges)")
        self.num_exams = arrays.num_exams
        self.num_classes = arrays.num_classes
        self.exam_id = arrays.exam_id
        self.exam_to_graph_start = arrays.exam_to_graph_start
        self.exam_to_graph_end = arrays.exam_to_graph_end
        self.graph_lead = arrays.graph_lead
        self.graph_beat_index = arrays.graph_beat_index
        self.graph_node_ptr = arrays.graph_node_ptr
        self.graph_edge_ptr = arrays.graph_edge_ptr

        if self._compact_v2:
            assert arrays.graph_leads is not None
            if arrays.graph_leads.size > 0:
                lead_min = int(arrays.graph_leads.min())
                lead_max = int(arrays.graph_leads.max())
                if lead_min < 0 or lead_max >= self.num_leads:
                    raise ValueError(
                        f"{self.h5_path}: graph_leads values span [{lead_min}, {lead_max}] but "
                        f"num_leads={self.num_leads} expects [0, {self.num_leads})."
                    )
        elif self.graph_lead.size > 0:
            lead_min = int(self.graph_lead.min())
            lead_max = int(self.graph_lead.max())
            if lead_min < 0 or lead_max >= self.num_leads:
                raise ValueError(
                    f"{self.h5_path}: graph_lead values span [{lead_min}, {lead_max}] but "
                    f"num_leads={self.num_leads} expects [0, {self.num_leads}). This signals "
                    "a dataset/model num_leads mismatch. Fix the config rather than letting "
                    "the lead embedding fail (or silently clamp) inside the model forward."
                )

        if self.exam_indices.size == 0:
            raise ValueError("exam_indices is empty")
        if self.subgraph_representation.adjacency == "dual_visibility" and not self._compact_v2:
            raise ValueError(
                "subgraph_representation.adjacency='dual_visibility' requires a compact_nodes_v2 dataset"
            )
        if self.exam_indices.min() < 0 or self.exam_indices.max() >= self.num_exams:
            raise ValueError(
                f"exam_indices out of range [0, {self.num_exams}): "
                f"got [{self.exam_indices.min()}, {self.exam_indices.max()}]"
            )

    @property
    def h5(self) -> h5py.File:
        if self._h5 is None:
            self._h5 = h5py.File(
                self.h5_path,
                "r",
                rdcc_nbytes=64 * 1024 * 1024,
                rdcc_nslots=100_003,
            )
            self._datasets = {name: self._h5[name] for name in self._dataset_names()}
        return self._h5

    def _dataset_names(self) -> tuple[str, ...]:
        if self._compact_v2:
            return ("node_t_sample", "node_y_q")
        return ("node_x", "node_t", "edge_index")

    @property
    def rng(self) -> np.random.Generator:
        """Augmentation generator, created in each worker from its torch seed and the DDP rank."""
        if self._rng is None:
            self._rng = np.random.default_rng([torch.initial_seed(), self._rank])
        return self._rng

    @property
    def datasets(self) -> dict[str, h5py.Dataset]:
        if self._datasets is None:
            _ = self.h5
        assert self._datasets is not None
        return self._datasets

    def close(self) -> None:
        if self._h5 is not None:
            self._h5.close()
            self._h5 = None
            self._datasets = None

    def __len__(self) -> int:
        return int(self.exam_indices.size)

    @property
    def labels(self) -> np.ndarray:
        """``[len(self), num_classes]`` multi-hot labels in dataset order."""
        return self._arrays.exam_labels[self.exam_indices]

    def effective_edges_per_exam(self) -> np.ndarray:
        """Per-exam subgraph edge count for run summaries.

        On ``compact_nodes_v2`` files, ``exam_n_edges`` stores the upper-NVG
        edge count indexed at build time (avoiding a full scan of the 15.6 GB
        node store at startup); under ``dual_visibility``, exact upper-plus-lower
        edge counts are computed in :func:`training.efficiency.graph_reduction_stats`.
        """
        if self._compact_v2:
            if self.subgraph_representation.adjacency in ("stored_visibility", "dual_visibility"):
                assert self._arrays.exam_n_edges is not None
                counts = self._arrays.exam_n_edges.astype(np.int64)
            else:
                assert self._arrays.graph_n_nodes is not None
                graph_edge_counts = np.maximum(self._arrays.graph_n_nodes.astype(np.int64) - 1, 0)
                prefix = np.empty(graph_edge_counts.size + 1, dtype=np.int64)
                prefix[0] = 0
                np.cumsum(graph_edge_counts, dtype=np.int64, out=prefix[1:])
                counts = prefix[self.exam_to_graph_end] - prefix[self.exam_to_graph_start]
            if self.symmetrize_edges:
                counts = counts * 2
            return counts
        if self.subgraph_representation.adjacency == "stored_visibility":
            graph_edge_counts = np.diff(self.graph_edge_ptr)
        else:
            graph_edge_counts = np.maximum(np.diff(self.graph_node_ptr) - 1, 0)
        prefix = np.empty(graph_edge_counts.size + 1, dtype=np.int64)
        prefix[0] = 0
        np.cumsum(graph_edge_counts, dtype=np.int64, out=prefix[1:])
        counts = prefix[self.exam_to_graph_end] - prefix[self.exam_to_graph_start]
        if self.symmetrize_edges:
            counts = counts * 2
        return counts

    def _getitem_compact_v2(self, item_idx: int, exam_idx: int) -> HierData:
        return compact_dataset.read_compact_exam(self, item_idx, exam_idx)

    def _getitems_compact_v2(self, indices: list[int]) -> PackedBatch:
        return compact_dataset.read_compact_batch(self, indices)

    def __getitem__(self, idx: int) -> HierData:
        item_idx = operator.index(idx)
        if item_idx < 0:
            item_idx += len(self)
        if item_idx < 0 or item_idx >= len(self):
            raise IndexError(f"dataset index out of range: {idx}")
        exam_idx = int(self.exam_indices[item_idx])
        if self._compact_v2:
            return self._getitem_compact_v2(item_idx, exam_idx)
        validate = not bool(self._validated_items[item_idx])
        dsets = self.datasets

        g_start = int(self.exam_to_graph_start[exam_idx])
        g_end = int(self.exam_to_graph_end[exam_idx])
        num_subgraphs = g_end - g_start
        if num_subgraphs == 0:
            raise RuntimeError(f"Exam {exam_idx} (id={self.exam_id[exam_idx]!r}) has no subgraphs")

        graph_lead = self.graph_lead[g_start:g_end].astype(np.int64)
        graph_beat = self.graph_beat_index[g_start:g_end].astype(np.int64)

        node_ptr = self.graph_node_ptr[g_start : g_end + 1]
        n_start = int(node_ptr[0])
        n_end = int(node_ptr[-1])
        node_x = dsets["node_x"][n_start:n_end]
        node_t = dsets["node_t"][n_start:n_end]
        local_node_ptr = node_ptr - n_start

        if self.subgraph_representation.adjacency == "stored_visibility":
            edge_ptr = self.graph_edge_ptr[g_start : g_end + 1]
            e_start = int(edge_ptr[0])
            e_end = int(edge_ptr[-1])
            edge_index = dsets["edge_index"][:, e_start:e_end].astype(np.int64)
            local_edge_ptr = edge_ptr - e_start
            edge_offsets = np.repeat(local_node_ptr[:-1], np.diff(local_edge_ptr))
            edge_index = edge_index + edge_offsets[None, :]
        else:
            edge_index = np.empty((2, 0), dtype=np.int64)
            local_edge_ptr = np.zeros(num_subgraphs + 1, dtype=np.int64)

        edge_index, edge_attr = materialize_subgraph_representation(
            edge_index,
            local_node_ptr,
            node_t,
            node_x,
            self.edge_attr_names,
            self.subgraph_representation,
            local_edge_ptr=local_edge_ptr,
            symmetrize_edges=self.symmetrize_edges,
            validate=validate,
        )

        node_counts = np.diff(local_node_ptr)
        subgraph_node_batch = np.repeat(np.arange(num_subgraphs, dtype=np.int64), node_counts)

        super_edge_index, super_edge_step = _build_super_edges(
            graph_lead, graph_beat, validate=validate
        )
        if validate:
            self._validated_items[item_idx] = True

        timing: dict[str, torch.Tensor] = {}
        if self.beat_timing:
            assert self._arrays.beat_fields is not None
            fields = {name: v[g_start:g_end] for name, v in self._arrays.beat_fields.items()}
            node_rpeak_t, beat_feat, beat_rpeak_t = beat_timing(
                graph_lead, fields, node_counts, node_t, self._arrays.sampling_rate
            )
            timing = {
                "node_rpeak_t": torch.from_numpy(node_rpeak_t),
                "beat_feat": torch.from_numpy(beat_feat),
                "beat_rpeak_t": torch.from_numpy(beat_rpeak_t),
            }

        return HierData(
            x=torch.from_numpy(np.ascontiguousarray(node_x)).float(),
            edge_index=torch.from_numpy(np.ascontiguousarray(edge_index)).long(),
            edge_attr=torch.from_numpy(np.ascontiguousarray(edge_attr)).float(),
            subgraph_node_batch=torch.from_numpy(subgraph_node_batch).long(),
            super_edge_index=torch.from_numpy(super_edge_index).long(),
            super_edge_step=torch.from_numpy(super_edge_step).long(),
            subgraph_lead=torch.from_numpy(graph_lead).long(),
            subgraph_exam=torch.zeros(num_subgraphs, dtype=torch.long),
            subgraph_beat=torch.from_numpy(graph_beat).long(),
            y=torch.from_numpy(self._arrays.exam_labels[exam_idx].astype(np.float32)),
            **timing,
        )

    @property
    def packed(self) -> bool:
        """True when ``__getitems__`` returns one :class:`PackedBatch`."""
        representation = self.subgraph_representation
        adj_ok = representation.adjacency == "stored_visibility" or (
            self._compact_v2 and representation.adjacency == "dual_visibility"
        )
        return (
            adj_ok
            and representation.edge_attributes == "derived"
            and not self.symmetrize_edges
            and set(self.edge_attr_names) <= {"delta_t", "delta_y"}
        )

    def __getitems__(self, indices: list[int]) -> PackedBatch | list[HierData]:
        """Read one batch. The DataLoader calls this with the positions of a batch.

        A packed dataset returns the stored arrays of the exams, one after the
        other, with the same first-visit validation as ``__getitem__``. The
        augmentation, when set, applies to this batch only.
        """
        if not self.packed:
            return [self[i] for i in indices]
        if self._compact_v2:
            return self._getitems_compact_v2(indices)
        dsets = self.datasets
        exams = self.exam_indices[np.asarray(indices, dtype=np.int64)]
        g_start = self.exam_to_graph_start[exams]
        g_end = self.exam_to_graph_end[exams]
        if np.any(g_end == g_start):
            bad = int(exams[np.flatnonzero(g_end == g_start)[0]])
            raise RuntimeError(f"Exam {bad} (id={self.exam_id[bad]!r}) has no subgraphs")
        n_lo, n_hi = self.graph_node_ptr[g_start], self.graph_node_ptr[g_end]
        e_lo, e_hi = self.graph_edge_ptr[g_start], self.graph_edge_ptr[g_end]
        node_at = np.concatenate(([0], np.cumsum(n_hi - n_lo)))
        edge_at = np.concatenate(([0], np.cumsum(e_hi - e_lo)))
        graph_at = np.concatenate(([0], np.cumsum(g_end - g_start)))
        num_graphs = int(graph_at[-1])

        node_x = np.empty((node_at[-1], dsets["node_x"].shape[1]), dtype=np.float32)
        node_t = np.empty(node_at[-1], dtype=np.float32)
        edge_index = np.empty((2, edge_at[-1]), dtype=dsets["edge_index"].dtype)
        graph_nodes = np.empty(num_graphs, dtype=np.int32)
        graph_edges = np.empty(num_graphs, dtype=np.int32)
        graph_lead = np.empty(num_graphs, dtype=self.graph_lead.dtype)
        graph_beat = np.empty(num_graphs, dtype=self.graph_beat_index.dtype)
        graph_keep = np.ones(num_graphs, dtype=bool)
        exam_graphs = (g_end - g_start).astype(np.int32)
        if self.beat_timing:
            beat_fields = self._arrays.beat_fields
            assert beat_fields is not None
            node_rpeak_t = np.empty(node_at[-1], dtype=np.float32)
            beat_feat = np.empty((num_graphs, len(BEAT_FEATURE_NAMES)), dtype=np.float32)
            beat_rpeak_t = np.empty(num_graphs, dtype=np.float32)
        super_edge_index: list[np.ndarray] = []
        super_edge_step: list[np.ndarray] = []
        kept_before = 0
        max_lead_beats = 0
        for k, item_idx in enumerate(indices):
            nodes = np.s_[node_at[k] : node_at[k + 1]]
            edges = np.s_[edge_at[k] : edge_at[k + 1]]
            graphs = np.s_[graph_at[k] : graph_at[k + 1]]
            dsets["node_x"].read_direct(node_x, np.s_[n_lo[k] : n_hi[k]], nodes)
            dsets["node_t"].read_direct(node_t, np.s_[n_lo[k] : n_hi[k]], nodes)
            if e_hi[k] > e_lo[k]:
                dsets["edge_index"].read_direct(
                    edge_index, np.s_[:, e_lo[k] : e_hi[k]], np.s_[:, edges]
                )
            local_node_ptr = self.graph_node_ptr[g_start[k] : g_end[k] + 1] - n_lo[k]
            local_edge_ptr = self.graph_edge_ptr[g_start[k] : g_end[k] + 1] - e_lo[k]
            graph_nodes[graphs] = np.diff(local_node_ptr)
            graph_edges[graphs] = np.diff(local_edge_ptr)
            graph_lead[graphs] = self.graph_lead[g_start[k] : g_end[k]]
            graph_beat[graphs] = self.graph_beat_index[g_start[k] : g_end[k]]
            exam_lead = graph_lead[graphs].astype(np.int64)

            validate = not bool(self._validated_items[item_idx])
            if validate:
                exam_local = edge_index[:, edges].astype(np.int64)
                exam_local += np.repeat(local_node_ptr[:-1], graph_edges[graphs])[None, :]
                validate_stored_graphs(
                    exam_local, local_node_ptr, local_edge_ptr, int(n_hi[k] - n_lo[k])
                )
            if self.beat_timing:
                fields = {name: v[g_start[k] : g_end[k]] for name, v in beat_fields.items()}
                node_rpeak_t[nodes], beat_feat[graphs], beat_rpeak_t[graphs] = beat_timing(
                    exam_lead,
                    fields,
                    graph_nodes[graphs],
                    node_t[nodes],
                    self._arrays.sampling_rate,
                )
            if self.augment is not None and self.augment.lead_dropout_p > 0:
                graph_keep[graphs] = self._lead_keep(exam_lead)
            keep = graph_keep[graphs]
            exam_super_edges, exam_super_step = _build_super_edges(
                exam_lead[keep],
                graph_beat[graphs][keep].astype(np.int64),
                validate=validate,
            )
            super_edge_index.append(exam_super_edges + kept_before)
            super_edge_step.append(exam_super_step)
            exam_graphs[k] = int(keep.sum())
            kept_before += exam_graphs[k]
            max_lead_beats = max(max_lead_beats, int(np.bincount(exam_lead[keep]).max(initial=0)))
            if validate:
                self._validated_items[item_idx] = True

        timing: dict[str, np.ndarray] = {}
        if self.beat_timing:
            timing = {
                "node_rpeak_t": node_rpeak_t,
                "beat_feat": beat_feat,
                "beat_rpeak_t": beat_rpeak_t,
            }
        if not graph_keep.all():
            node_keep = np.repeat(graph_keep, graph_nodes)
            edge_index = edge_index[:, np.repeat(graph_keep, graph_edges)]
            node_x, node_t = node_x[node_keep], node_t[node_keep]
            graph_nodes, graph_edges = graph_nodes[graph_keep], graph_edges[graph_keep]
            graph_lead, graph_beat = graph_lead[graph_keep], graph_beat[graph_keep]
            timing = {
                name: value[node_keep] if name == "node_rpeak_t" else value[graph_keep]
                for name, value in timing.items()
            }
        if self.augment is not None:
            self._jitter_amplitude(node_x, graph_lead, graph_nodes, exam_graphs)

        return PackedBatch(
            x=torch.from_numpy(node_x),
            node_t=torch.from_numpy(node_t),
            edge_index=torch.from_numpy(edge_index),
            graph_nodes=torch.from_numpy(graph_nodes),
            graph_edges=torch.from_numpy(graph_edges),
            graph_lead=torch.from_numpy(graph_lead),
            graph_beat=torch.from_numpy(graph_beat),
            exam_graphs=torch.from_numpy(exam_graphs),
            super_edge_index=torch.from_numpy(
                np.concatenate(super_edge_index, axis=1).astype(np.int32)
            ),
            super_edge_step=torch.from_numpy(np.concatenate(super_edge_step).astype(np.int8)),
            y=torch.from_numpy(self._arrays.exam_labels[exams].astype(np.float32).reshape(-1)),
            edge_attr_names=tuple(self.edge_attr_names),
            max_lead_beats=max_lead_beats,
            max_beat_nodes=int(graph_nodes.max()),
            **{name: torch.from_numpy(value) for name, value in timing.items()},
        )

    def _lead_keep(self, exam_lead: np.ndarray) -> np.ndarray:
        """Graph mask of one exam after lead dropout."""
        assert self.augment is not None
        leads = np.unique(exam_lead)
        if leads.size < 2 or self.rng.random() >= self.augment.lead_dropout_p:
            return np.ones(exam_lead.size, dtype=bool)
        count = min(int(self.rng.integers(1, self.augment.lead_dropout_max + 1)), leads.size - 1)
        dropped = self.rng.choice(leads, size=count, replace=False)
        return ~np.isin(exam_lead, dropped)

    def _jitter_amplitude(
        self,
        node_x: np.ndarray,
        graph_lead: np.ndarray,
        graph_nodes: np.ndarray,
        exam_graphs: np.ndarray,
    ) -> None:
        """Scale and perturb the node amplitudes (column 0) in place."""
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
        state["_datasets"] = None
        state["_rng"] = None
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
