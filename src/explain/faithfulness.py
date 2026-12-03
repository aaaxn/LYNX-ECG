"""Deletion / insertion faithfulness curves for node-level ECG explanations.

A faithful explanation should rank nodes so that removing the top-ranked ones
collapses the prediction fastest (deletion) and restoring them recovers it
fastest (insertion). We measure this with the standard perturbation protocol
(Petsiuk et al., 2018, "RISE"): walk a node-importance ranking from most to
least important and, at each step, replace the chosen nodes' features with the
attribution *baseline* (graph structure held fixed, mirroring how Integrated
Gradients defines "absence"). The area under the resulting probability curve is
the metric:

- ``deletion_auc``: lower is better (important nodes removed first => the target
  probability drops early).
- ``insertion_auc``: higher is better (important nodes restored first => the
  probability recovers early).

The same function scores any node-level ranking, so it evaluates both the
Integrated-Gradients attribution (:mod:`explain.attribution`) and the attention
maps (via :func:`expand_subgraph_scores_to_nodes` for the per-beat gate). The
faithfulness *signal*, a ranking beating a random ranking, is an empirical
property of a trained model; this module computes the curves, the caller
compares rankings.

Limitation (relevant for the paper's faithfulness section): "removing" a node
zeros its features but keeps its edges, so a GIN/GATv2 message still flows
through the now-baseline node to its neighbours. This is the standard
perturbation protocol and matches IG's notion of absence, but it can
*underestimate* the importance of hub nodes whose edges bridge beats, relative
to true node deletion (drop node + re-index + remove edges).
"""

from __future__ import annotations

import torch


def expand_subgraph_scores_to_nodes(
    subgraph_scores: torch.Tensor, subgraph_node_batch: torch.Tensor
) -> torch.Tensor:
    """Broadcast per-subgraph importance to per-node importance.

    Attention is computed at subgraph (beat) granularity; to score it with the
    node-level deletion/insertion protocol, each node inherits its subgraph's
    score. ``subgraph_scores`` is ``[num_subgraphs]`` and the result is ``[N]``
    aligned with the node feature rows.
    """
    if subgraph_scores.dim() != 1:
        raise ValueError(f"subgraph_scores must be 1-D, got shape {tuple(subgraph_scores.shape)}")
    num_subgraphs = int(subgraph_node_batch.max()) + 1 if subgraph_node_batch.numel() else 0
    if subgraph_scores.numel() != num_subgraphs:
        raise ValueError(
            f"subgraph_scores has {subgraph_scores.numel()} entries but "
            f"subgraph_node_batch implies {num_subgraphs} subgraphs (ids 0..max); "
            f"ids must be contiguous from 0"
        )
    return subgraph_scores[subgraph_node_batch]
