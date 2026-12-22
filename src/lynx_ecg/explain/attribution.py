"""Integrated Gradients over node features, and what every gradient audit shares."""

from __future__ import annotations

from contextlib import AbstractContextManager, nullcontext
from typing import Any

import numpy as np
import torch
from torch import Tensor

from lynx_ecg.model.beat_encoder import BeatGraphEncoder
from lynx_ecg.model.lynx import LynxECGModel
from lynx_ecg.training.dataset import ExamGraphDataset

MICRO_BATCH = 8


def replicate_inputs(inputs: dict[str, Any], n: int) -> dict[str, Any]:
    """Tile the model inputs ``n`` times as independent copies in one batch."""
    nodes, beats = inputs["x"].shape[0], inputs["subgraph_lead"].shape[0]
    batch_size = int(inputs["batch_size"])
    out = dict(inputs)
    for key in ("x", "edge_attr", "beat_feat"):
        out[key] = inputs[key].repeat(n, 1)
    for key in ("subgraph_lead", "node_rpeak_t", "beat_rpeak_t"):
        out[key] = inputs[key].repeat(n)
    offsets = {"subgraph_node_batch": beats, "subgraph_exam": batch_size}
    for key, step in offsets.items():
        out[key] = torch.cat([inputs[key] + i * step for i in range(n)])
    out["edge_index"] = torch.cat([inputs["edge_index"] + i * nodes for i in range(n)], dim=1)
    out["batch_size"] = n * batch_size
    return out


def frozen_view_codes(model: LynxECGModel, inputs: dict[str, Any]) -> AbstractContextManager[None]:
    """Keep the upper/lower visibility codes of the input graph while features move.

    The codes are step functions of the features, which would put jumps on an IG path.
    """
    encoder = model.subgraph_encoder
    if isinstance(encoder, BeatGraphEncoder):
        return encoder.fixed_pair_codes(inputs["edge_attr"])
    return nullcontext()


def estimate_feature_medians(
    dataset: ExamGraphDataset, *, max_nodes: int = 100_000, seed: int = 0
) -> Tensor:
    """Per-feature median of node features ``x``, the feature-median IG baseline.

    Exams are read in a seeded random order until ``max_nodes`` nodes are collected, and a
    seeded subset of exactly ``max_nodes`` is kept. The caller must pass training exams.
    """
    rng = np.random.default_rng(seed)
    chunks: list[np.ndarray] = []
    total = 0
    for idx in rng.permutation(len(dataset)).tolist():
        chunks.append(np.asarray(dataset.__getitems__([idx]).x.numpy(), dtype=np.float64))
        total += chunks[-1].shape[0]
        if total >= max_nodes:
            break
    nodes = np.concatenate(chunks, axis=0)
    if nodes.shape[0] > max_nodes:
        nodes = nodes[rng.choice(nodes.shape[0], size=max_nodes, replace=False)]
    return torch.from_numpy(np.median(nodes, axis=0).astype(np.float32))


def node_integrated_gradients(
    model: LynxECGModel,
    inputs: dict[str, Any],
    *,
    target_class: int,
    baseline: Tensor | None = None,
    steps: int = 64,
    derived_edges: bool = False,
) -> tuple[Tensor, float, float]:
    """``(node importance [N], logit gap, completeness gap)`` of one exam and class.

    With ``derived_edges`` the ``delta_y`` column of ``edge_attr`` follows the path, recomputed
    from each interpolated ``x``; the visibility view codes stay those of the input graph.
    """
    x = inputs["x"]
    baseline = torch.zeros_like(x) if baseline is None else baseline.to(x.device, x.dtype)

    def with_x(copies: dict[str, Any], values: Tensor) -> dict[str, Any]:
        copies["x"] = values
        if derived_edges:
            src, dst = copies["edge_index"]
            copies["edge_attr"] = torch.stack(
                [copies["edge_attr"][:, 0], values[dst, 0] - values[src, 0]], dim=1
            )
        return copies

    with frozen_view_codes(model, inputs):
        delta = x - baseline
        alphas = (torch.arange(steps, dtype=x.dtype, device=x.device) + 0.5) / steps
        path = baseline.unsqueeze(0) + alphas.view(-1, 1, 1) * delta.unsqueeze(0)
        grad_sum = torch.zeros_like(x)
        for chunk in path.split(MICRO_BATCH):
            values = chunk.reshape(-1, x.shape[1]).detach().requires_grad_(True)
            logits = model(**with_x(replicate_inputs(inputs, len(chunk)), values)).logits
            (grad,) = torch.autograd.grad(logits[:, target_class].sum(), values)
            grad_sum += grad.reshape(chunk.shape).sum(dim=0)
        attribution = delta * (grad_sum / steps)
        with torch.no_grad():
            ends = with_x(replicate_inputs(inputs, 2), torch.cat([x, baseline], dim=0))
            logits = model(**ends).logits
    gap = float(logits[0, target_class] - logits[1, target_class])
    completeness_gap = abs(float(attribution.sum()) - gap)
    return attribution.sum(dim=1).detach(), gap, completeness_gap
