from __future__ import annotations

import torch

from models.hier_model import LynxECGModel
from training.beat_timing import BEAT_FEATURE_NAMES


def ring_subgraph_inputs(num_subgraphs: int = 4, k_nodes: int = 6) -> dict:
    """Create directed ``src < dst`` per-beat inputs compatible with BeatGraphGPS."""
    x = torch.randn(num_subgraphs * k_nodes, 2)
    node_rpeak_t = torch.linspace(-0.3, 0.35, k_nodes).repeat(num_subgraphs)
    edges, edge_attrs, node_batch = [], [], []
    for s in range(num_subgraphs):
        offset = s * k_nodes
        for i in range(k_nodes - 1):
            src, dst = offset + i, offset + i + 1
            edges.append([src, dst])
            edge_attrs.append(
                [float(node_rpeak_t[dst] - node_rpeak_t[src]), float(x[dst, 0] - x[src, 0])]
            )
        if k_nodes >= 3:
            src, dst = offset, offset + k_nodes - 1
            edges.append([src, dst])
            edge_attrs.append(
                [float(node_rpeak_t[dst] - node_rpeak_t[src]), float(x[dst, 0] - x[src, 0])]
            )
        node_batch.extend([s] * k_nodes)
    return {
        "x": x,
        "edge_index": torch.tensor(edges, dtype=torch.long).T,
        "edge_attr": torch.tensor(edge_attrs, dtype=torch.float32),
        "subgraph_node_batch": torch.tensor(node_batch, dtype=torch.long),
        "node_rpeak_t": node_rpeak_t,
        "beat_feat": 0.1 * torch.randn(num_subgraphs, len(BEAT_FEATURE_NAMES)),
        "beat_rpeak_t": 0.8 * torch.arange(num_subgraphs, dtype=torch.float32),
    }


def single_exam_ring_inputs(k_nodes: int = 6) -> dict:
    base = ring_subgraph_inputs(num_subgraphs=4, k_nodes=k_nodes)
    base.update(
        subgraph_lead=torch.tensor([0, 0, 1, 1]),
        subgraph_exam=torch.tensor([0, 0, 0, 0]),
        batch_size=1,
    )
    return base


def tiny_hier_model(num_leads: int = 2) -> LynxECGModel:
    return LynxECGModel(
        num_classes=5,
        num_leads=num_leads,
        hidden_channels=16,
        beat_encoder_layers=1,
        beat_encoder_mlp_hidden=32,
        beat_encoder_heads=2,
        axial_heads=2,
    )


def with_beat_timing(inputs: dict) -> dict:
    num_nodes = inputs["x"].shape[0]
    num_subgraphs = inputs["subgraph_lead"].shape[0]
    beats = torch.arange(num_subgraphs, dtype=torch.float32)
    return {
        **inputs,
        "node_rpeak_t": torch.arange(num_nodes, dtype=torch.float32) / 10,
        "beat_feat": (beats / 10).unsqueeze(1).repeat(1, len(BEAT_FEATURE_NAMES)),
        "beat_rpeak_t": beats,
    }
