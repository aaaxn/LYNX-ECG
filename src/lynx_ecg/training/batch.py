"""A batch of exams as the loader reads it, and the model inputs built from it on the device."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any, SupportsIndex

import torch
from torch import Tensor


@dataclass(frozen=True)
class ExamBatch:
    """Arrays in exam, lead, beat, node order. ``edges`` counts nodes from the start of each beat."""

    x: Tensor
    node_t: Tensor
    node_rpeak_t: Tensor
    edges: Tensor
    graph_nodes: Tensor
    graph_edges: Tensor
    graph_lead: Tensor
    beat_feat: Tensor
    beat_rpeak_t: Tensor
    exam_graphs: Tensor
    y: Tensor
    max_lead_beats: int
    max_beat_nodes: int
    edge_attr_names: tuple[str, ...]
    zero_edge_attr: bool

    @property
    def num_exams(self) -> int:
        return self.exam_graphs.size(0)

    def _tensors(self) -> dict[str, Tensor]:
        return {name: value for name, value in vars(self).items() if isinstance(value, Tensor)}

    def _map(self, change: Callable[[Tensor], Tensor]) -> ExamBatch:
        return replace(self, **{name: change(value) for name, value in self._tensors().items()})

    def pin_memory(self) -> ExamBatch:
        return self._map(Tensor.pin_memory)

    def __reduce_ex__(self, protocol: SupportsIndex, /):
        """Send one shared memory block from a loader worker instead of one per tensor."""
        if torch.utils.data.get_worker_info() is None:
            return super().__reduce_ex__(protocol)
        layout, size = {}, 0
        for name, value in self._tensors().items():
            layout[name] = (size, value.nbytes, value.dtype, value.shape)
            size += value.nbytes + -value.nbytes % 64
        storage = torch.UntypedStorage._new_shared(size, device=torch.device("cpu"))
        block = torch.empty(0, dtype=torch.uint8).set_(storage)
        for name, (start, nbytes, _, _) in layout.items():
            block[start : start + nbytes] = vars(self)[name].flatten().view(torch.uint8)
        others = {name: value for name, value in vars(self).items() if name not in layout}
        return _from_shared_block, (block, layout, others)

    def model_inputs(self, device: torch.device) -> dict[str, Any]:
        """Move the arrays to ``device`` and build the arguments of ``LynxECGModel.forward``."""
        batch = self._map(lambda value: value.to(device, non_blocking=True))
        graph_nodes, graph_edges = batch.graph_nodes.long(), batch.graph_edges.long()
        num_graphs, num_edges = graph_nodes.size(0), batch.edges.size(1)
        node_start = torch.cumsum(graph_nodes, dim=0) - graph_nodes
        edge_index = batch.edges + torch.repeat_interleave(
            node_start, graph_edges, output_size=num_edges
        )
        if self.zero_edge_attr:
            edge_attr = batch.x.new_zeros((num_edges, len(self.edge_attr_names)))
        else:
            source, target = edge_index
            values = {"delta_t": batch.node_t, "delta_y": batch.x[:, 0]}
            columns = [values[name] for name in self.edge_attr_names]
            edge_attr = torch.stack([value[target] - value[source] for value in columns], dim=1)
        return {
            "x": batch.x,
            "edge_index": edge_index,
            "edge_attr": edge_attr,
            "subgraph_node_batch": torch.repeat_interleave(
                torch.arange(num_graphs, device=device), graph_nodes, output_size=batch.x.size(0)
            ),
            "subgraph_lead": batch.graph_lead.long(),
            "subgraph_exam": torch.repeat_interleave(
                torch.arange(self.num_exams, device=device),
                batch.exam_graphs.long(),
                output_size=num_graphs,
            ),
            "batch_size": self.num_exams,
            "node_rpeak_t": batch.node_rpeak_t,
            "beat_feat": batch.beat_feat,
            "beat_rpeak_t": batch.beat_rpeak_t,
            "max_lead_beats": self.max_lead_beats,
            "max_beat_nodes": self.max_beat_nodes,
        }


def _from_shared_block(block: Tensor, layout: dict, others: dict) -> ExamBatch:
    tensors = {
        name: block[start : start + nbytes].view(dtype).view(shape)
        for name, (start, nbytes, dtype, shape) in layout.items()
    }
    return ExamBatch(**tensors, **others)
