"""Structural node and subgraph occlusion with exact Dual-NVG topology rebuild."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import torch
from torch_geometric.utils import subgraph

from config.train_models import SubgraphRepresentationConfig
from dataset.nvg_int import build_dual_nvg_time_int_batch, build_nvg_time_int_batch
from explain._inputs import validate_input_keys
from explain.timeline import rebuild_dual_nvg_batch
from models.hier_model import LynxECGModel
from training.dataset import _temporal_chain_edges


class EmptySubgraphError(ValueError):
    """A structural deletion would leave at least one subgraph with no nodes."""


class EmptyExamError(ValueError):
    """A structural subgraph deletion would leave at least one exam with none."""


@dataclass(frozen=True)
class TargetScore:
    """Raw target logit and its sigmoid probability from one forward pass."""

    logit: float
    probability: float


@dataclass(frozen=True)
class CascadingNodeDeletionResult:
    """Inputs and audit counts after node deletion with empty-subgraph cascade."""

    inputs: dict[str, Any]
    removed_nodes: int
    removed_subgraphs: int


def _validated_remove_mask(
    inputs: dict[str, Any], remove_mask: torch.Tensor, unit: Literal["nodes", "subgraphs"]
) -> torch.Tensor:
    validate_input_keys(inputs)
    rows: torch.Tensor = inputs["x" if unit == "nodes" else "subgraph_lead"]
    if remove_mask.shape != (rows.shape[0],):
        raise ValueError(
            f"remove_mask must have shape ({rows.shape[0]},) to align with {unit}, "
            f"got {tuple(remove_mask.shape)}"
        )
    if remove_mask.dtype != torch.bool:
        raise ValueError(f"remove_mask must be bool, got {remove_mask.dtype}")
    return remove_mask.to(rows.device)


def _empty_groups(membership: torch.Tensor, keep: torch.Tensor, count: int) -> torch.Tensor:
    sizes = torch.bincount(membership[keep], minlength=count)
    return (sizes == 0).nonzero(as_tuple=False).flatten()


def _keep_nodes(
    inputs: dict[str, Any],
    keep: torch.Tensor,
    *,
    rebuild_visibility: bool,
    representation: SubgraphRepresentationConfig | None = None,
    exact_coords: tuple[np.ndarray, np.ndarray] | None = None,
    edge_attr_names: Sequence[str] = ("delta_t", "delta_y"),
    node_feature_names: Sequence[str] = (),
) -> dict[str, Any]:
    device = inputs["x"].device
    out = dict(inputs)
    out.pop("max_beat_nodes", None)
    new_x = inputs["x"][keep]
    new_rpeak_t = inputs["node_rpeak_t"][keep]
    new_batch = inputs["subgraph_node_batch"][keep]
    if rebuild_visibility and "dt_consecutive" in node_feature_names:
        col = list(node_feature_names).index("dt_consecutive")
        new_x = new_x.clone()
        dt_fwd = torch.zeros_like(new_rpeak_t)
        if new_rpeak_t.numel() > 1:
            same = new_batch[:-1] == new_batch[1:]
            dt_fwd[:-1] = torch.where(same, new_rpeak_t[1:] - new_rpeak_t[:-1], 0.0)
        new_x[:, col] = dt_fwd.to(new_x.dtype)
    out["x"] = new_x
    out["node_rpeak_t"] = new_rpeak_t
    out["subgraph_node_batch"] = new_batch

    if rebuild_visibility:
        rep = representation if representation is not None else SubgraphRepresentationConfig()
        n_sub = int(inputs["subgraph_lead"].shape[0])
        counts = torch.bincount(new_batch, minlength=n_sub).cpu().numpy().astype(np.int64)
        node_ptr = np.empty(n_sub + 1, dtype=np.int64)
        node_ptr[0] = 0
        np.cumsum(counts, dtype=np.int64, out=node_ptr[1:])
        if rep.adjacency == "temporal_chain":
            edges_np = _temporal_chain_edges(node_ptr)
        elif exact_coords is not None:
            t_u16, y_i16 = exact_coords
            if t_u16.size != inputs["x"].shape[0] or y_i16.size != inputs["x"].shape[0]:
                raise ValueError("exact_coords length must match inputs['x'].shape[0]")
            keep_np = keep.detach().cpu().numpy()
            t_kept = np.ascontiguousarray(t_u16[keep_np], dtype=np.uint16)
            y_kept = np.ascontiguousarray(y_i16[keep_np], dtype=np.int16)
            builder = (
                build_dual_nvg_time_int_batch
                if rep.adjacency == "dual_visibility"
                else build_nvg_time_int_batch
            )
            edges_local, edge_counts = builder(t_kept, y_kept, node_ptr)
            edges_np = edges_local.astype(np.int64) + np.repeat(node_ptr[:-1], edge_counts)[None, :]
        else:
            edges_np = rebuild_dual_nvg_batch(
                new_rpeak_t.detach().cpu().numpy().astype(np.float64),
                new_x[:, 0].detach().cpu().numpy().astype(np.float64),
                node_ptr,
                dual=(rep.adjacency == "dual_visibility"),
            )
        edges = torch.from_numpy(edges_np).to(device=device, dtype=torch.long)
        if rep.edge_attributes == "zero":
            attrs = torch.zeros(
                (edges.shape[1], inputs["edge_attr"].shape[1]),
                device=device,
                dtype=inputs["edge_attr"].dtype,
            )
        else:
            src, dst = edges[0], edges[1]
            deltas = {
                "delta_t": new_rpeak_t[dst] - new_rpeak_t[src],
                "delta_y": new_x[dst, 0] - new_x[src, 0],
            }
            attrs = torch.stack([deltas[name] for name in edge_attr_names], dim=1).to(
                dtype=inputs["edge_attr"].dtype
            )
    else:
        edges, attrs = subgraph(
            keep,
            inputs["edge_index"],
            edge_attr=inputs["edge_attr"],
            relabel_nodes=True,
            num_nodes=inputs["x"].shape[0],
        )
    out["edge_index"] = edges
    out["edge_attr"] = attrs
    return out


def delete_nodes(
    inputs: dict[str, Any],
    remove_mask: torch.Tensor,
    *,
    representation: SubgraphRepresentationConfig | None = None,
    exact_coords: tuple[np.ndarray, np.ndarray] | None = None,
    edge_attr_names: Sequence[str] = ("delta_t", "delta_y"),
    node_feature_names: Sequence[str] = (),
) -> dict[str, Any]:
    """Remove ``remove_mask`` nodes and rebuild beat edges (pass ``exact_coords`` for integer parity)."""
    keep = ~_validated_remove_mask(inputs, remove_mask, "nodes")
    n_sub = inputs["subgraph_lead"].shape[0]
    emptied = _empty_groups(inputs["subgraph_node_batch"], keep, n_sub)
    if emptied.numel():
        raise EmptySubgraphError(
            f"deletion would empty {emptied.numel()} of {n_sub} subgraph(s) "
            f"(ids {emptied.tolist()[:8]}{'...' if emptied.numel() > 8 else ''})"
        )
    return _keep_nodes(
        inputs,
        keep,
        rebuild_visibility=True,
        representation=representation,
        exact_coords=exact_coords,
        edge_attr_names=edge_attr_names,
        node_feature_names=node_feature_names,
    )


def delete_subgraphs(inputs: dict[str, Any], remove_mask: torch.Tensor) -> dict[str, Any]:
    """Structurally remove ``remove_mask`` beat subgraphs and relabel surviving subgraphs."""
    keep_sub = ~_validated_remove_mask(inputs, remove_mask, "subgraphs")
    batch_size = int(inputs["batch_size"])
    emptied = _empty_groups(inputs["subgraph_exam"], keep_sub, batch_size)
    if emptied.numel():
        raise EmptyExamError(
            f"deletion would empty {emptied.numel()} of {batch_size} exam(s) of every subgraph"
        )
    new_id = torch.cumsum(keep_sub.long(), 0) - 1
    node_keep = keep_sub[inputs["subgraph_node_batch"]]
    out = _keep_nodes(inputs, node_keep, rebuild_visibility=False)
    out["subgraph_node_batch"] = new_id[out["subgraph_node_batch"]]
    for key in ("beat_feat", "beat_rpeak_t", "subgraph_lead", "subgraph_exam"):
        out[key] = inputs[key][keep_sub]
    out.pop("max_lead_beats", None)
    out.pop("max_beat_nodes", None)
    return out


def delete_nodes_with_cascade(
    inputs: dict[str, Any],
    remove_mask: torch.Tensor,
    *,
    representation: SubgraphRepresentationConfig | None = None,
    exact_coords: tuple[np.ndarray, np.ndarray] | None = None,
    edge_attr_names: Sequence[str] = ("delta_t", "delta_y"),
    node_feature_names: Sequence[str] = (),
) -> CascadingNodeDeletionResult:
    """Delete nodes, cascading emptied beat subgraphs, and rebuild beat edges."""
    remove = _validated_remove_mask(inputs, remove_mask, "nodes")
    sgnb: torch.Tensor = inputs["subgraph_node_batch"]
    n_sub = inputs["subgraph_lead"].shape[0]
    keep = ~remove
    emptied_ids = _empty_groups(sgnb, keep, n_sub)

    current_inputs = inputs
    current_coords = exact_coords
    if emptied_ids.numel():
        remove_subgraphs = torch.zeros(n_sub, dtype=torch.bool, device=sgnb.device)
        remove_subgraphs[emptied_ids] = True
        surviving_nodes = ~remove_subgraphs[sgnb]
        current_inputs = delete_subgraphs(inputs, remove_subgraphs)
        if current_coords is not None:
            surv_np = surviving_nodes.detach().cpu().numpy()
            current_coords = (current_coords[0][surv_np], current_coords[1][surv_np])
        keep = keep[surviving_nodes]

    deleted_inputs = _keep_nodes(
        current_inputs,
        keep,
        rebuild_visibility=True,
        representation=representation,
        exact_coords=current_coords,
        edge_attr_names=edge_attr_names,
        node_feature_names=node_feature_names,
    )
    return CascadingNodeDeletionResult(
        inputs=deleted_inputs,
        removed_nodes=int(remove.sum().item()),
        removed_subgraphs=int(emptied_ids.numel()),
    )


def target_scores(
    model: LynxECGModel,
    inputs: dict[str, Any],
    *,
    target_classes: Sequence[int],
    target_exam: int = 0,
) -> dict[int, TargetScore]:
    """Return class logits and probabilities from one deterministic eval-mode forward pass."""
    validate_input_keys(inputs)
    batch_size = int(inputs["batch_size"])
    classes = tuple(target_classes)
    if not 0 <= target_exam < batch_size:
        raise ValueError(f"target_exam {target_exam} out of range [0, {batch_size})")
    if not classes or len(classes) != len(set(classes)):
        raise ValueError("target_classes must be non-empty and unique")
    if any(not 0 <= c < model.num_classes for c in classes):
        raise ValueError(f"target_classes must lie in [0, {model.num_classes})")

    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            logits = model(**inputs).logits[target_exam]
        return {
            c: TargetScore(logit=float(logits[c]), probability=float(torch.sigmoid(logits[c])))
            for c in classes
        }
    finally:
        model.train(was_training)
