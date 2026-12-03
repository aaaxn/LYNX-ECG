from __future__ import annotations

import torch

from models.hier_model import HierGNNModel


def ring_subgraph_inputs(num_subgraphs: int = 4, k_nodes: int = 4) -> dict:
    x = torch.randn(num_subgraphs * k_nodes, 2)
    edges, edge_attrs, node_batch = [], [], []
    for s in range(num_subgraphs):
        offset = s * k_nodes
        for i in range(k_nodes):
            edges.append([offset + i, offset + (i + 1) % k_nodes])
            edges.append([offset + (i + 1) % k_nodes, offset + i])
            edge_attrs.append([0.1 * (i + 1), 0.05 * (i + 1)])
            edge_attrs.append([0.1 * (i + 1), 0.05 * (i + 1)])
        node_batch.extend([s] * k_nodes)
    return {
        "x": x,
        "edge_index": torch.tensor(edges, dtype=torch.long).T,
        "edge_attr": torch.tensor(edge_attrs, dtype=torch.float32),
        "subgraph_node_batch": torch.tensor(node_batch, dtype=torch.long),
    }


def single_exam_ring_inputs(k_nodes: int = 4) -> dict:
    base = ring_subgraph_inputs(num_subgraphs=4, k_nodes=k_nodes)
    base.update(
        super_edge_index=torch.tensor([[0, 1, 2, 3], [1, 0, 3, 2]], dtype=torch.long),
        super_edge_step=torch.tensor([1, -1, 1, -1]),
        subgraph_lead=torch.tensor([0, 0, 1, 1]),
        subgraph_exam=torch.tensor([0, 0, 0, 0]),
        subgraph_beat=torch.tensor([0, 1, 0, 1]),
        batch_size=1,
    )
    return base


def tiny_hier_model(num_leads: int = 2) -> HierGNNModel:
    return HierGNNModel(
        num_classes=5,
        num_leads=num_leads,
        hidden_channels=16,
        beat_encoder_layers=1,
        beat_encoder_mlp_hidden=32,
        gatv2_heads=2,
        gatv2_layers=1,
    )
