from __future__ import annotations

import torch

from models.hier_model import LynxECGModel
from training.beat_timing import BEAT_FEATURE_NAMES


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
        "node_rpeak_t": torch.linspace(-0.3, 0.4, k_nodes).repeat(num_subgraphs),
        "beat_feat": 0.1 * torch.randn(num_subgraphs, len(BEAT_FEATURE_NAMES)),
        "beat_rpeak_t": 0.8 * torch.arange(num_subgraphs, dtype=torch.float32),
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


def tiny_hier_model(num_leads: int = 2) -> LynxECGModel:
    return LynxECGModel(
        num_classes=5,
        num_leads=num_leads,
        hidden_channels=16,
        beat_encoder="gine",
        beat_encoder_layers=1,
        beat_encoder_mlp_hidden=32,
        node_rpeak_time=True,
        phase1_readout="regional",
        axial_heads=2,
    )


def with_beat_timing(inputs: dict) -> dict:
    """Add the beat timing inputs of the loader to a hand-built forward-kwargs dict.

    Node ``i`` gets ``node_rpeak_t = i / 10``, beat ``s`` gets ``beat_rpeak_t = s``
    and ``beat_feat`` row ``s`` filled with ``s / 10``, so a test can see which rows
    survive an edit.
    """
    num_nodes = inputs["x"].shape[0]
    num_subgraphs = inputs["subgraph_lead"].shape[0]
    beats = torch.arange(num_subgraphs, dtype=torch.float32)
    return {
        **inputs,
        "node_rpeak_t": torch.arange(num_nodes, dtype=torch.float32) / 10,
        "beat_feat": (beats / 10).unsqueeze(1).repeat(1, len(BEAT_FEATURE_NAMES)),
        "beat_rpeak_t": beats,
    }
