"""A batch as the HDF5 stores it, and its expansion on the training device.

:meth:`PackedBatch.to` builds the same tensors that PyG collation of
``ExamGraphDataset[i]`` items gives, value for value.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import InitVar, dataclass, fields
from typing import SupportsIndex

import numpy as np
import torch
from numba import njit
from torch import Tensor


@dataclass(frozen=True)
class HierBatch:
    """The tensors of one batch, with the names of a collated ``HierData`` batch."""

    x: Tensor
    edge_index: Tensor
    edge_attr: Tensor
    subgraph_node_batch: Tensor
    super_edge_index: Tensor
    super_edge_step: Tensor
    subgraph_lead: Tensor
    subgraph_exam: Tensor
    subgraph_beat: Tensor
    y: Tensor
    num_graphs: int
    node_rpeak_t: Tensor | None = None
    beat_feat: Tensor | None = None
    beat_rpeak_t: Tensor | None = None
    max_lead_beats: int | None = None
    max_beat_nodes: InitVar[int | None] = None

    def __post_init__(self, max_beat_nodes: int | None) -> None:
        object.__setattr__(self, "max_beat_nodes", max_beat_nodes)

    def to(self, device: torch.device | str, non_blocking: bool = False) -> HierBatch:
        moved = {
            f.name: _move(getattr(self, f.name), device, non_blocking)
            for f in fields(self)
            if f.name not in ("num_graphs", "max_lead_beats")
        }
        return HierBatch(
            **moved,
            num_graphs=self.num_graphs,
            max_lead_beats=self.max_lead_beats,
            max_beat_nodes=self.max_beat_nodes,
        )


def _move(t: Tensor | None, device: torch.device | str, non_blocking: bool) -> Tensor | None:
    return None if t is None else t.to(device, non_blocking=non_blocking)


@njit(cache=True, boundscheck=True)
def _cpu_edges(
    local: np.ndarray, counts: np.ndarray, starts: np.ndarray, t: np.ndarray, x: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Expand offsets and both endpoint differences in one pass over packed edges."""
    n = local.shape[1]
    edges = np.empty((2, n), np.int64)
    attributes = np.empty((n, 2), np.float32)
    lo = 0
    for g in range(counts.size):
        hi = lo + counts[g]
        if hi < lo or hi > n:
            raise ValueError("graph_edges outside edge_index")
        start = starts[g]
        for i in range(lo, hi):
            src = start + local[0, i]
            dst = start + local[1, i]
            edges[0, i] = src
            edges[1, i] = dst
            attributes[i, 0] = t[dst] - t[src]
            attributes[i, 1] = x[dst, 0] - x[src, 0]
        lo = hi
    if lo != n:
        raise ValueError("graph_edges do not span edge_index")
    return edges, attributes


@dataclass(frozen=True)
class PackedBatch:
    """Stored arrays of the exams of one batch, in batch order.

    ``x`` and ``y`` are the tensors of the batch. ``edge_index`` is local to each beat
    graph, as stored. ``graph_nodes`` and
    ``graph_edges`` count the nodes and edges of each beat graph, and
    ``exam_graphs`` counts the beat graphs of each exam. The super edges index
    the beat graphs of the batch. ``edge_attr_names`` orders the columns of the
    edge attributes that :meth:`to` derives. The beat timing tensors are present
    only for a dataset with ``beat_timing``.
    """

    x: Tensor
    node_t: Tensor
    edge_index: Tensor
    graph_nodes: Tensor
    graph_edges: Tensor
    graph_lead: Tensor
    graph_beat: Tensor
    exam_graphs: Tensor
    super_edge_index: Tensor
    super_edge_step: Tensor
    y: Tensor
    edge_attr_names: tuple[str, ...]
    max_lead_beats: int
    node_rpeak_t: Tensor | None = None
    beat_feat: Tensor | None = None
    beat_rpeak_t: Tensor | None = None
    max_beat_nodes: int | None = None

    def __reduce_ex__(self, protocol: SupportsIndex, /):
        """Send one storage handle per worker batch instead of one per tensor."""
        worker = torch.utils.data.get_worker_info()
        if worker is None or not getattr(worker.dataset, "_compact_v2", False):
            return super().__reduce_ex__(protocol)
        layout = {}
        size = 0
        tensors = {}
        for name, v in vars(self).items():
            if isinstance(v, Tensor):
                size = (size + 63) & ~63
                layout[name] = (size, v.nbytes, v.dtype, v.shape)
                tensors[name] = v
                size += v.nbytes
        shared = torch.UntypedStorage._new_shared(size, device=torch.device("cpu"))
        data = torch.empty(0, dtype=torch.uint8).set_(shared)
        for name, v in tensors.items():
            start, nbytes, _, _ = layout[name]
            data[start : start + nbytes].view(v.dtype).view(v.shape).copy_(v)
        metadata = {k: v for k, v in vars(self).items() if k not in layout}
        return _unpack_shared, (data, layout, metadata)

    def _map(self, fn: Callable[[Tensor], Tensor]) -> PackedBatch:
        tensors = {
            f.name: None if getattr(self, f.name) is None else fn(getattr(self, f.name))
            for f in fields(self)
            if f.name not in ("edge_attr_names", "max_lead_beats", "max_beat_nodes")
        }
        return PackedBatch(
            **tensors,
            edge_attr_names=self.edge_attr_names,
            max_lead_beats=self.max_lead_beats,
            max_beat_nodes=self.max_beat_nodes,
        )

    @property
    def num_graphs(self) -> int:
        return self.exam_graphs.size(0)

    def pin_memory(self) -> PackedBatch:
        return self._map(lambda t: t.pin_memory())

    def to(self, device: torch.device | str, non_blocking: bool = False) -> HierBatch:
        """Move the arrays to ``device`` and build the batch tensors there.

        Every output size comes from a tensor shape, so no step waits for the device.
        """
        p = self._map(lambda t: t.to(device, non_blocking=non_blocking))
        num_nodes = p.x.size(0)
        num_edges = p.edge_index.size(1)
        num_subgraphs = p.graph_nodes.size(0)
        graph_nodes = p.graph_nodes.long()
        node_start = torch.cumsum(graph_nodes, dim=0) - graph_nodes
        if (
            p.x.device.type == "cpu"
            and num_edges >= 65536
            and p.edge_attr_names == ("delta_t", "delta_y")
            and p.x.dtype == p.node_t.dtype == torch.float32
            and not (p.x.requires_grad or p.node_t.requires_grad)
        ):
            edges, attributes = _cpu_edges(
                p.edge_index.numpy(),
                p.graph_edges.numpy(),
                node_start.numpy(),
                p.node_t.numpy(),
                p.x.numpy(),
            )
            edge_index, edge_attr = torch.from_numpy(edges), torch.from_numpy(attributes)
        else:
            edge_index = p.edge_index + torch.repeat_interleave(
                node_start, p.graph_edges.long(), output_size=num_edges
            )
            src, dst = edge_index[0], edge_index[1]
            columns = {
                "delta_t": lambda: p.node_t[dst] - p.node_t[src],
                "delta_y": lambda: p.x[dst, 0] - p.x[src, 0],
            }
            edge_attr = torch.stack([columns[name]() for name in self.edge_attr_names], dim=1)
        subgraphs = torch.arange(num_subgraphs, device=graph_nodes.device)
        exams = torch.arange(p.exam_graphs.size(0), device=graph_nodes.device)
        return HierBatch(
            x=p.x,
            edge_index=edge_index,
            edge_attr=edge_attr,
            subgraph_node_batch=torch.repeat_interleave(
                subgraphs, graph_nodes, output_size=num_nodes
            ),
            super_edge_index=p.super_edge_index.long(),
            super_edge_step=p.super_edge_step.long(),
            subgraph_lead=p.graph_lead.long(),
            subgraph_exam=torch.repeat_interleave(
                exams, p.exam_graphs.long(), output_size=num_subgraphs
            ),
            subgraph_beat=p.graph_beat.long(),
            y=p.y,
            num_graphs=self.num_graphs,
            node_rpeak_t=p.node_rpeak_t,
            beat_feat=p.beat_feat,
            beat_rpeak_t=p.beat_rpeak_t,
            max_lead_beats=self.max_lead_beats,
            max_beat_nodes=self.max_beat_nodes,
        )


def _unpack_shared(data: Tensor, layout: dict, metadata: dict) -> PackedBatch:
    tensors = {
        name: data[start : start + nbytes].view(dtype).view(shape)
        for name, (start, nbytes, dtype, shape) in layout.items()
    }
    tensors["y"] = tensors["y"].clone()
    return PackedBatch(**tensors, **metadata)
