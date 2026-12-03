"""A batch as the HDF5 stores it, and its expansion on the training device.

PyG collation builds every tensor of a batch in the loader worker: 64-bit
edge indices with node offsets, edge attributes, and the node-to-subgraph
vector. For a batch of 128 exams these are about 50 MiB, which a worker
copies to shared memory and the main process copies to pinned memory.

:class:`PackedBatch` holds the stored arrays of the exams, one after the
other, and the per-graph counts: about 13 MiB. :meth:`PackedBatch.to` moves
them to a device and builds there the same tensors that PyG collation of
``ExamGraphDataset[i]`` items gives, value for value.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, fields

import torch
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

    def to(self, device: torch.device | str, non_blocking: bool = False) -> HierBatch:
        moved = {
            f.name: getattr(self, f.name).to(device, non_blocking=non_blocking)
            for f in fields(self)
            if f.name != "num_graphs"
        }
        return HierBatch(**moved, num_graphs=self.num_graphs)


@dataclass(frozen=True)
class PackedBatch:
    """Stored arrays of the exams of one batch, in batch order.

    ``x`` and ``y`` are the tensors of the batch. ``edge_index`` is local to each beat
    graph, as stored. ``graph_nodes`` and
    ``graph_edges`` count the nodes and edges of each beat graph, and
    ``exam_graphs`` counts the beat graphs of each exam. The super edges index
    the beat graphs of the batch. ``edge_attr_names`` orders the columns of the
    edge attributes that :meth:`to` derives.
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

    def _map(self, fn: Callable[[Tensor], Tensor]) -> PackedBatch:
        tensors = {
            f.name: fn(getattr(self, f.name)) for f in fields(self) if f.name != "edge_attr_names"
        }
        return PackedBatch(**tensors, edge_attr_names=self.edge_attr_names)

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
        edge_index = p.edge_index.long() + torch.repeat_interleave(
            node_start, p.graph_edges.long(), output_size=num_edges
        )
        src, dst = edge_index[0], edge_index[1]
        columns = {
            "delta_t": lambda: p.node_t[dst] - p.node_t[src],
            "delta_y": lambda: p.x[dst, 0] - p.x[src, 0],
        }
        subgraphs = torch.arange(num_subgraphs, device=graph_nodes.device)
        exams = torch.arange(p.exam_graphs.size(0), device=graph_nodes.device)
        return HierBatch(
            x=p.x,
            edge_index=edge_index,
            edge_attr=torch.stack([columns[name]() for name in self.edge_attr_names], dim=1),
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
        )
