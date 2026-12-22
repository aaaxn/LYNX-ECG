"""Delete nodes or whole beats from one exam's model inputs, rebuilding what depends on them."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch import Tensor
from torch_geometric.utils import subgraph

from lynx_ecg.explain.timeline import ExamTimeline, rr_features, stored_edges
from lynx_ecg.model.lynx import BEAT_FEATURE_NAMES


class EmptyExamError(ValueError):
    """A deletion would leave the exam with no beat."""


def _neighbors(lead: np.ndarray, index: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Previous and next entry of ``index`` in the same lead, ``-1`` at the edges."""
    same = lead[1:] == lead[:-1]
    before, after = np.full(index.size, -1), np.full(index.size, -1)
    before[1:] = np.where(same, index[:-1], -1)
    after[:-1] = np.where(same, index[1:], -1)
    return before, after


def _refreshed_beat_feat(inputs: dict[str, Any], keep: np.ndarray) -> Tensor:
    """``beat_feat`` of the kept beats, as if they were the only beats of the recording.

    Only beats that lost a neighbour change, so deleting whole leads keeps every row exact.
    """
    lead = inputs["subgraph_lead"].cpu().numpy()
    kept = np.flatnonzero(keep)
    old_prev, old_next = _neighbors(lead, np.arange(lead.size))
    new_prev, new_next = _neighbors(lead[kept], kept)
    changed = (new_prev != old_prev[kept]) | (new_next != old_next[kept])
    out = inputs["beat_feat"][torch.from_numpy(keep).to(inputs["beat_feat"].device)].clone()
    if not changed.any():
        return out
    r_peak = inputs["beat_rpeak_t"].cpu().numpy().astype(np.float64)[kept]
    features = rr_features(r_peak, lead[kept][1:] == lead[kept][:-1])
    features["first"] = (new_prev < 0) & (new_next >= 0)
    features["last"] = (new_prev >= 0) & (new_next < 0)
    features["only"] = (new_prev < 0) & (new_next < 0)
    for name, values in features.items():
        fresh = torch.from_numpy(values[changed].astype(np.float32))
        out[changed, BEAT_FEATURE_NAMES.index(name)] = fresh.to(out.device)
    return out


def delete_subgraphs(inputs: dict[str, Any], remove_mask: Tensor) -> dict[str, Any]:
    """Remove whole beats of a single exam; the surviving beats keep their stored edges."""
    keep = ~remove_mask.to(inputs["x"].device)
    if not keep.any():
        raise EmptyExamError("deletion would empty the exam of every beat")
    node_keep = keep[inputs["subgraph_node_batch"]]
    edge_index, edge_attr = subgraph(
        node_keep,
        inputs["edge_index"],
        edge_attr=inputs["edge_attr"],
        relabel_nodes=True,
        num_nodes=node_keep.numel(),
    )
    new_beat_id = torch.cumsum(keep.long(), 0) - 1
    out = {k: v for k, v in inputs.items() if k not in ("max_lead_beats", "max_beat_nodes")}
    out["x"] = inputs["x"][node_keep]
    out["node_rpeak_t"] = inputs["node_rpeak_t"][node_keep]
    out["edge_index"], out["edge_attr"] = edge_index, edge_attr
    out["subgraph_node_batch"] = new_beat_id[inputs["subgraph_node_batch"][node_keep]]
    out["beat_feat"] = _refreshed_beat_feat(inputs, keep.cpu().numpy())
    for key in ("beat_rpeak_t", "subgraph_lead", "subgraph_exam"):
        out[key] = inputs[key][keep]
    return out


def delete_nodes(
    inputs: dict[str, Any],
    remove_mask: Tensor,
    timeline: ExamTimeline,
    coords: tuple[np.ndarray, np.ndarray],
) -> tuple[dict[str, Any], int]:
    """Remove nodes and rebuild beat edges; return the new inputs and the beats emptied.

    ``coords`` are the stored integer coordinates of the exam's nodes, so the edges are exact.
    """
    batch = inputs["subgraph_node_batch"]
    keep = ~remove_mask.to(batch.device)
    n_beats = inputs["subgraph_lead"].shape[0]
    empty = torch.bincount(batch[keep], minlength=n_beats) == 0
    t_u16, y_i16 = coords
    if empty.any():
        surviving = ~empty[batch]
        inputs = delete_subgraphs(inputs, empty)
        t_u16, y_i16 = t_u16[surviving.cpu().numpy()], y_i16[surviving.cpu().numpy()]
        keep = keep[surviving]

    out = {k: v for k, v in inputs.items() if k != "max_beat_nodes"}
    x, rpeak_t = inputs["x"][keep], inputs["node_rpeak_t"][keep]
    batch = inputs["subgraph_node_batch"][keep]
    if "dt_consecutive" in timeline.node_features:
        forward = torch.zeros_like(rpeak_t)
        forward[:-1] = torch.where(batch[:-1] == batch[1:], rpeak_t[1:] - rpeak_t[:-1], 0.0)
        x = x.clone()
        x[:, timeline.node_features.index("dt_consecutive")] = forward.to(x.dtype)

    kept = keep.cpu().numpy()
    counts = torch.bincount(batch, minlength=inputs["subgraph_lead"].shape[0]).cpu().numpy()
    edges = stored_edges(timeline.representation.adjacency, t_u16[kept], y_i16[kept], counts)
    edge_index = torch.from_numpy(edges).to(x.device)
    if timeline.representation.edge_attributes == "zero":
        edge_attr = inputs["edge_attr"].new_zeros(
            (edge_index.shape[1], inputs["edge_attr"].shape[1])
        )
    else:
        src, dst = edge_index
        deltas = {"delta_t": rpeak_t[dst] - rpeak_t[src], "delta_y": x[dst, 0] - x[src, 0]}
        edge_attr = torch.stack([deltas[n] for n in timeline.edge_attr_names], dim=1).to(
            inputs["edge_attr"].dtype
        )
    out |= {"x": x, "node_rpeak_t": rpeak_t, "subgraph_node_batch": batch}
    out |= {"edge_index": edge_index, "edge_attr": edge_attr}
    return out, int(empty.sum())
