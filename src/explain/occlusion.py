"""Structural node and subgraph occlusion with exact Dual-NVG topology rebuild."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import torch
from torch import Tensor
from torch_geometric.utils import subgraph

from config.train_models import SubgraphRepresentationConfig
from dataset.nvg_int import build_dual_nvg_time_int_batch, build_nvg_time_int_batch
from explain._inputs import validate_input_keys
from explain.timeline import rebuild_dual_nvg_batch
from models.axial import REGION_WINDOWS_S
from models.hier_model import LynxECGModel
from training.beat_timing import BEAT_FEATURE_NAMES
from training.dataset import _temporal_chain_edges

_BEAT_COL = {name: i for i, name in enumerate(BEAT_FEATURE_NAMES)}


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
    if "dt_consecutive" in node_feature_names:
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
    rebuild_visibility: bool = True,
) -> dict[str, Any]:
    """Remove ``remove_mask`` nodes and rebuild beat edges (pass ``exact_coords`` for integer parity).

    ``rebuild_visibility=False`` keeps the induced subgraph of the stored edges
    instead (the no-rebuild sensitivity arm); ``dt_consecutive`` is refreshed
    either way when listed in ``node_feature_names``.
    """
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
        rebuild_visibility=rebuild_visibility,
        representation=representation,
        exact_coords=exact_coords,
        edge_attr_names=edge_attr_names,
        node_feature_names=node_feature_names,
    )


def _neighbor_index(group_change: torch.Tensor, index: torch.Tensor) -> tuple[Tensor, Tensor]:
    """Return ``(prev, next)`` positions inside each contiguous group, ``-1`` at its edges."""
    n = index.numel()
    prev = torch.full((n,), -1, dtype=torch.long, device=index.device)
    nxt = torch.full((n,), -1, dtype=torch.long, device=index.device)
    if n > 1:
        same = ~group_change[1:]
        prev[1:] = torch.where(same, index[:-1], -1)
        nxt[:-1] = torch.where(same, index[1:], -1)
    return prev, nxt


def _group_change(lead: Tensor, exam: Tensor) -> Tensor:
    change = torch.ones(lead.numel(), dtype=torch.bool, device=lead.device)
    if lead.numel() > 1:
        change[1:] = (lead[1:] != lead[:-1]) | (exam[1:] != exam[:-1])
    return change


def refresh_neighbor_beat_features(inputs: dict[str, Any], keep_sub: Tensor) -> Tensor:
    """Return surviving ``beat_feat`` with neighbour-dependent columns recomputed.

    ``rr_prev``, ``rr_next``, ``log_rr_ratio``, ``hr_local`` and the
    ``first``/``last``/``only`` flags are recomputed, with the formulas of
    :func:`training.beat_timing.beat_timing`, for every surviving beat whose
    previous or next same-(exam, lead) neighbour changed, as if the survivors
    were the only beats of the recording. Beats whose neighbours all survive
    keep their stored row bit-for-bit (so whole-lead deletion is exact).
    Unit-intrinsic columns (span, ``t_center``, polarity, original nodes) never change.
    """
    lead, exam = inputs["subgraph_lead"], inputs["subgraph_exam"]
    stored = inputs["beat_feat"]
    device = stored.device
    index = torch.arange(lead.numel(), device=device)
    old_prev, old_next = _neighbor_index(_group_change(lead, exam), index)
    kept = index[keep_sub]
    new_prev, new_next = _neighbor_index(_group_change(lead[kept], exam[kept]), kept)
    changed = (new_prev != old_prev[kept]) | (new_next != old_next[kept])
    out = stored[keep_sub].clone()
    if not bool(changed.any()):
        return out

    r = inputs["beat_rpeak_t"].to(device=device, dtype=torch.float64)
    r_kept = r[kept]
    zero = torch.zeros_like(r_kept)
    rr_prev = torch.where(new_prev >= 0, r_kept - r[new_prev.clamp(min=0)], zero)
    rr_next = torch.where(new_next >= 0, r[new_next.clamp(min=0)] - r_kept, zero)
    has_prev, has_next = rr_prev > 0, rr_next > 0
    both = has_prev & has_next
    log_ratio = torch.where(
        both, torch.log(rr_next.clamp(min=1e-12) / rr_prev.clamp(min=1e-12)), zero
    )
    count = has_prev.double() + has_next.double()
    mean_rr = (rr_prev + rr_next) / count.clamp(min=1.0)
    hr_local = torch.where(count > 0, 60.0 / mean_rr.clamp(min=1e-3) / 100.0, zero)
    first = (new_prev < 0) & (new_next >= 0)
    last = (new_prev >= 0) & (new_next < 0)
    only = (new_prev < 0) & (new_next < 0)
    fresh = {
        "rr_prev": rr_prev,
        "rr_next": rr_next,
        "log_rr_ratio": log_ratio,
        "hr_local": hr_local,
        "first": first.double(),
        "last": last.double(),
        "only": only.double(),
    }
    for name, values in fresh.items():
        col = _BEAT_COL[name]
        out[changed, col] = values[changed].to(out.dtype)
    return out


def delete_subgraphs(inputs: dict[str, Any], remove_mask: torch.Tensor) -> dict[str, Any]:
    """Structurally remove ``remove_mask`` beat subgraphs and relabel surviving subgraphs.

    Surviving beats get fresh neighbour timing features
    (:func:`refresh_neighbor_beat_features`), so no beat keeps an RR interval
    to a deleted neighbour.
    """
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
    out["beat_feat"] = refresh_neighbor_beat_features(inputs, keep_sub)
    for key in ("beat_rpeak_t", "subgraph_lead", "subgraph_exam"):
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
    rebuild_visibility: bool = True,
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
        rebuild_visibility=rebuild_visibility,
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


def _window_key(lo: float, hi: float) -> str:
    return f"[{lo:g},{hi:g})"


READOUT_WINDOW_KEYS: tuple[str, ...] = tuple(_window_key(lo, hi) for lo, hi in REGION_WINDOWS_S)


def empty_readout_window_fraction(
    node_rpeak_t: Tensor, subgraph_node_batch: Tensor, num_subgraphs: int
) -> dict[str, float]:
    """Fraction of subgraphs with no node inside each regional readout window.

    Keys are :data:`READOUT_WINDOW_KEYS` (``"[lo,hi)"`` in seconds from R, from
    :data:`models.axial.REGION_WINDOWS_S`). An empty window pools to zero in
    :class:`models.axial.RegionalReadout`, so a deletion that empties windows
    also changes the readout's input distribution.
    """
    if node_rpeak_t.shape != subgraph_node_batch.shape or node_rpeak_t.ndim != 1:
        raise ValueError("node_rpeak_t and subgraph_node_batch must be matching 1-D tensors")
    if num_subgraphs <= 0:
        raise ValueError(f"num_subgraphs must be positive, got {num_subgraphs}")
    out: dict[str, float] = {}
    for key, (lo, hi) in zip(READOUT_WINDOW_KEYS, REGION_WINDOWS_S, strict=True):
        inside = (node_rpeak_t >= lo) & (node_rpeak_t < hi)
        counts = torch.bincount(subgraph_node_batch[inside], minlength=num_subgraphs)
        out[key] = float((counts[:num_subgraphs] == 0).double().mean())
    return out


def random_matched_node_mask(
    reference_mask: Tensor, subgraph_node_batch: Tensor, rng: np.random.Generator
) -> Tensor:
    """Random control mask deleting as many nodes per beat as ``reference_mask``.

    Nodes are drawn uniformly without replacement from all nodes of each beat
    (overlap with ``reference_mask`` is allowed, so any per-beat count is feasible).
    """
    if reference_mask.dtype != torch.bool or reference_mask.ndim != 1:
        raise ValueError("reference_mask must be a 1-D bool tensor")
    if reference_mask.shape != subgraph_node_batch.shape:
        raise ValueError("reference_mask and subgraph_node_batch must have the same shape")
    batch = subgraph_node_batch.detach().cpu().numpy().astype(np.int64)
    ref = reference_mask.detach().cpu().numpy()
    if batch.size == 0:
        return reference_mask.clone()
    n_groups = int(batch.max()) + 1
    quota = np.bincount(batch[ref], minlength=n_groups)
    order = np.lexsort((rng.random(batch.size), batch))
    sorted_batch = batch[order]
    group_start = np.searchsorted(sorted_batch, np.arange(n_groups), side="left")
    rank = np.arange(batch.size) - group_start[sorted_batch]
    out = np.zeros(batch.size, dtype=bool)
    out[order] = rank < quota[sorted_batch]
    return torch.from_numpy(out).to(reference_mask.device)
