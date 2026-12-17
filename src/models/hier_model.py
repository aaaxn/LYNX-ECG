from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn

from models.axial import (
    REGION_WINDOWS_S,
    BeatLeadTransformer,
    ClassQueryPool,
    RegionalReadout,
)
from models.beat_graph_gps import (
    NODE_GEOM_FEATURE_DIM,
    BeatGraphGPS,
    compute_node_geom_features,
)
from training.beat_timing import BEAT_FEATURE_NAMES


@dataclass
class AttentionMaps:
    """Faithful attention surfaced from one forward pass."""

    inter_lead: torch.Tensor
    lead_present: torch.Tensor
    intra_lead_gate: torch.Tensor
    subgraph_exam: torch.Tensor
    subgraph_lead: torch.Tensor
    inter_lead_per_class: torch.Tensor
    intra_beat: list[torch.Tensor]
    lead_self_attn: list[torch.Tensor] | None = None
    regional_gate: torch.Tensor | None = None


@dataclass
class ModelOutput:
    logits: torch.Tensor
    attention: AttentionMaps | None = None


class LynxECGModel(nn.Module):
    """LYNX v3 hierarchical model for multi-label 12-lead ECG classification."""

    def __init__(
        self,
        num_classes: int,
        num_leads: int = 12,
        in_channels: int = 2,
        edge_dim: int = 2,
        hidden_channels: int = 128,
        beat_encoder_layers: int = 3,
        beat_encoder_mlp_hidden: int = 256,
        beat_encoder_heads: int = 4,
        dropout: float = 0.08,
        head_hidden_multiplier: float = 0.5,
        head_dropout: float = 0.12,
        axial_layers: int = 2,
        axial_lead_layers: int = 1,
        axial_heads: int = 4,
        axial_dropout: float | None = None,
        beat_encoder_attn_dropout: float | None = None,
        beat_encoder_layerscale_init: float = 0.1,
        beat_encoder_ffn_mult: float = 2.0,
    ) -> None:
        hparams = {k: v for k, v in locals().items() if k not in ("self", "__class__")}
        super().__init__()
        self.hparams: dict[str, Any] = hparams
        self.num_classes = num_classes
        self.num_leads = num_leads
        self.hidden_channels = hidden_channels
        eff_in_channels = in_channels + 1 + NODE_GEOM_FEATURE_DIM
        self.subgraph_encoder = BeatGraphGPS(
            in_channels=eff_in_channels,
            hidden_channels=hidden_channels,
            mlp_hidden=beat_encoder_mlp_hidden,
            num_layers=beat_encoder_layers,
            edge_dim=edge_dim,
            num_heads=beat_encoder_heads,
            dropout=dropout,
            attn_dropout=beat_encoder_attn_dropout,
            layerscale_init=beat_encoder_layerscale_init,
            ffn_mult=beat_encoder_ffn_mult,
        )
        self.regional_readout = RegionalReadout(hidden_channels, windows=REGION_WINDOWS_S)
        self.axial = BeatLeadTransformer(
            hidden_channels=hidden_channels,
            num_leads=num_leads,
            num_beat_features=len(BEAT_FEATURE_NAMES),
            num_heads=axial_heads,
            beat_layers=axial_layers,
            lead_layers=axial_lead_layers,
            dropout=dropout if axial_dropout is None else axial_dropout,
        )
        self.class_query_pool = ClassQueryPool(
            hidden_channels=hidden_channels,
            num_classes=num_classes,
            num_heads=axial_heads,
            hidden_multiplier=head_hidden_multiplier,
            dropout=head_dropout,
        )

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        subgraph_node_batch: torch.Tensor,
        subgraph_lead: torch.Tensor,
        subgraph_exam: torch.Tensor,
        batch_size: int = 1,
        *,
        node_rpeak_t: torch.Tensor,
        beat_feat: torch.Tensor,
        beat_rpeak_t: torch.Tensor,
        return_attention: bool = False,
        max_lead_beats: int | None = None,
        max_beat_nodes: int | None = None,
    ) -> ModelOutput:
        """Run the full LYNX v3 hierarchy and return :class:`ModelOutput`."""
        num_subgraphs = subgraph_lead.size(0)
        geom = compute_node_geom_features(x, node_rpeak_t, subgraph_node_batch)
        node_in = torch.cat([x, node_rpeak_t.unsqueeze(-1).to(x.dtype), geom], dim=-1)

        nodes, intra_beat_attn = self.subgraph_encoder.node_embeddings(
            node_in,
            edge_index,
            edge_attr,
            batch=subgraph_node_batch,
            num_subgraphs=num_subgraphs,
            node_rpeak_t=node_rpeak_t,
            node_y=x[:, 0],
            return_attention=return_attention,
            max_beat_nodes=max_beat_nodes,
        )
        axial_args = (beat_feat, beat_rpeak_t, subgraph_lead, subgraph_exam, batch_size)
        if not return_attention:
            subgraph_emb = self.regional_readout(
                nodes, node_rpeak_t, subgraph_node_batch, num_subgraphs
            )
            lead_emb, lead_present, _ = self.axial(
                subgraph_emb, *axial_args, max_len=max_lead_beats
            )
            logits, _ = self.class_query_pool(lead_emb, lead_present)
            return ModelOutput(logits=logits)

        subgraph_emb, regional_gate = self.regional_readout(
            nodes, node_rpeak_t, subgraph_node_batch, num_subgraphs, return_gate=True
        )
        lead_emb, lead_present, intra_gate, lead_self_attn = self.axial(
            subgraph_emb, *axial_args, max_len=max_lead_beats, return_lead_attention=True
        )
        logits, per_class = self.class_query_pool(lead_emb, lead_present)
        assert intra_beat_attn is not None
        attention = AttentionMaps(
            inter_lead=per_class.mean(dim=1),
            lead_present=lead_present,
            intra_lead_gate=intra_gate,
            subgraph_exam=subgraph_exam,
            subgraph_lead=subgraph_lead,
            inter_lead_per_class=per_class,
            intra_beat=intra_beat_attn,
            lead_self_attn=lead_self_attn,
            regional_gate=regional_gate,
        )
        return ModelOutput(logits=logits, attention=attention)
