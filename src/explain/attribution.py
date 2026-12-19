from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from explain._inputs import validate_input_keys
from explain.replicate import replicate_inputs
from models.hier_model import LynxECGModel


@dataclass
class NodeAttribution:
    """Result of an Integrated Gradients attribution for one exam and class."""

    node_importance: torch.Tensor
    feature_importance: torch.Tensor
    target_class: int
    target_exam: int
    prediction_gap: float
    completeness_gap: float


def _check_derived_delta_y(inputs: dict[str, Any]) -> None:
    edge_attr: torch.Tensor = inputs["edge_attr"]
    if edge_attr.ndim != 2 or edge_attr.shape[1] != 2:
        raise ValueError(
            "recompute_derived_edges needs a 2-column (delta_t, delta_y) edge_attr, "
            f"got shape {tuple(edge_attr.shape)}"
        )
    src, dst = inputs["edge_index"]
    x = inputs["x"]
    derived = x[dst, 0] - x[src, 0]
    if not torch.allclose(edge_attr[:, 1], derived.to(edge_attr.dtype), rtol=1e-4, atol=1e-5):
        raise ValueError("edge_attr[:, 1] is not delta_y = x[dst, 0] - x[src, 0]")


def estimate_feature_medians(
    dataset: Sequence[Any], *, max_nodes: int = 100_000, seed: int = 0
) -> torch.Tensor:
    """Return the ``[F]`` float32 per-feature median of node features ``x``.

    The v1 paper's feature-median IG baseline. Exams are visited in a seeded
    random order until ``max_nodes`` nodes are collected; if the last exam
    overshoots, a seeded uniform subset of exactly ``max_nodes`` nodes is kept.
    Pass a training-split dataset: a baseline estimated on CODE-Test or PTB-XL
    would leak the held-out sets.
    """
    if max_nodes < 1:
        raise ValueError(f"max_nodes must be >= 1, got {max_nodes}")
    n_exams = len(dataset)
    if n_exams == 0:
        raise ValueError("dataset is empty")
    rng = np.random.default_rng(seed)
    chunks: list[np.ndarray] = []
    total = 0
    for idx in rng.permutation(n_exams).tolist():
        x = np.asarray(dataset[idx].x.detach().cpu().numpy(), dtype=np.float64)
        if x.ndim != 2:
            raise ValueError(f"exam {idx}: x must be [N, F], got shape {x.shape}")
        chunks.append(x)
        total += x.shape[0]
        if total >= max_nodes:
            break
    nodes = np.concatenate(chunks, axis=0)
    if nodes.shape[0] == 0:
        raise ValueError("dataset has no nodes")
    if nodes.shape[0] > max_nodes:
        nodes = nodes[rng.choice(nodes.shape[0], size=max_nodes, replace=False)]
    return torch.from_numpy(np.median(nodes, axis=0).astype(np.float32))


def integrated_gradients(
    model: LynxECGModel,
    inputs: dict[str, Any],
    *,
    target_class: int,
    target_exam: int = 0,
    baseline: torch.Tensor | None = None,
    steps: int = 64,
    micro_batch: int = 16,
    recompute_derived_edges: bool = False,
) -> NodeAttribution:
    """Attribute ``target_class`` logit of ``target_exam`` to input node features ``x``.

    With ``recompute_derived_edges`` the 2-column ``(delta_t, delta_y)``
    ``edge_attr`` follows the path: ``delta_y = x[dst, 0] - x[src, 0]`` is
    recomputed from each interpolated ``x`` (and at both endpoints), while the
    discrete Dual-NVG view codes (upper vs lower visibility) stay frozen to the
    input graph so the path has no step-function jumps. Completeness and
    ``prediction_gap`` therefore hold for that frozen-code smooth path. The
    stored ``delta_y`` must already be derived from ``x``.
    """
    validate_input_keys(inputs)
    if steps < 1:
        raise ValueError(f"steps must be >= 1, got {steps}")
    if micro_batch < 1:
        raise ValueError(f"micro_batch must be >= 1, got {micro_batch}")

    attributed: torch.Tensor = inputs["x"]
    batch_size = int(inputs["batch_size"])
    if not 0 <= target_exam < batch_size:
        raise ValueError(f"target_exam {target_exam} out of range [0, {batch_size})")
    if not 0 <= target_class < model.num_classes:
        raise ValueError(f"target_class {target_class} out of range [0, {model.num_classes})")

    if baseline is None:
        baseline = torch.zeros_like(attributed)
    elif baseline.shape != attributed.shape:
        raise ValueError(
            f"baseline shape {tuple(baseline.shape)} != x shape {tuple(attributed.shape)}"
        )
    else:
        baseline = baseline.to(device=attributed.device, dtype=attributed.dtype)
    if recompute_derived_edges:
        _check_derived_delta_y(inputs)

    def with_x(rep_inputs: dict[str, Any], x: torch.Tensor) -> dict[str, Any]:
        rep_inputs["x"] = x
        if recompute_derived_edges:
            src, dst = rep_inputs["edge_index"]
            rep_inputs["edge_attr"] = torch.stack(
                [rep_inputs["edge_attr"][:, 0], x[dst, 0] - x[src, 0]], dim=1
            )
        return rep_inputs

    was_training = model.training
    model.eval()
    enc = model.subgraph_encoder
    prev_attr = getattr(enc, "_frozen_codes_edge_attr", None)
    prev_sub = getattr(enc, "_frozen_codes_subgraphs", None)
    try:
        if recompute_derived_edges and hasattr(enc, "_frozen_codes_edge_attr"):
            n_sub = int(inputs["subgraph_exam"].shape[0])
            if n_sub > 0:
                enc._frozen_codes_edge_attr = inputs["edge_attr"].detach()
                enc._frozen_codes_subgraphs = n_sub
        delta = attributed - baseline
        n_items, n_features = attributed.shape
        alphas = (
            torch.arange(steps, dtype=attributed.dtype, device=attributed.device) + 0.5
        ) / steps
        all_interp = baseline.unsqueeze(0) + alphas.view(-1, 1, 1) * delta.unsqueeze(0)

        grad_sum = torch.zeros_like(attributed)
        for start in range(0, steps, micro_batch):
            chunk_n = min(micro_batch, steps - start)
            rep_inputs = replicate_inputs(inputs, chunk_n)
            chunk = (
                all_interp[start : start + chunk_n]
                .reshape(chunk_n * n_items, n_features)
                .detach()
                .requires_grad_(True)
            )
            logits = model(**with_x(rep_inputs, chunk)).logits
            copy_offsets = torch.arange(chunk_n, device=attributed.device) * batch_size
            target_logits = logits[target_exam + copy_offsets, target_class]
            (grad,) = torch.autograd.grad(target_logits.sum(), chunk)
            grad_sum += grad.reshape(chunk_n, n_items, n_features).sum(dim=0)

        avg_grad = grad_sum / steps
        feature_importance = delta * avg_grad
        importance = feature_importance.sum(dim=1)

        with torch.no_grad():
            endpoints_inputs = with_x(
                replicate_inputs(inputs, 2), torch.cat([attributed, baseline], dim=0)
            )
            endpoint_logits = model(**endpoints_inputs).logits
            f_x = endpoint_logits[target_exam, target_class]
            f_b = endpoint_logits[target_exam + batch_size, target_class]
        prediction_gap = float(f_x - f_b)
        completeness_gap = abs(float(feature_importance.sum()) - prediction_gap)
    finally:
        if hasattr(enc, "_frozen_codes_edge_attr"):
            enc._frozen_codes_edge_attr = prev_attr
            enc._frozen_codes_subgraphs = prev_sub
        model.train(was_training)

    return NodeAttribution(
        node_importance=importance.detach(),
        feature_importance=feature_importance.detach(),
        target_class=target_class,
        target_exam=target_exam,
        prediction_gap=prediction_gap,
        completeness_gap=completeness_gap,
    )
