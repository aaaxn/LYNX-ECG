"""LYNX-ECG: nodes to beats, beats to leads, leads to diagnoses."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor, nn

from lynx_ecg.config.training import BeatEncoderType, RhythmSource
from lynx_ecg.model.beat_encoder import (
    NUM_GEOMETRY_FEATURES,
    BeatGraphEncoder,
    PointwiseEncoder,
    node_geometry,
)
from lynx_ecg.model.beat_lead import BeatLeadTransformer, ClassQueryPool, RegionalReadout

BEAT_FEATURE_NAMES = (
    "rr_prev",
    "rr_next",
    "beat_span",
    "log_rr_ratio",
    "hr_local",
    "t_center",
    "first",
    "last",
    "only",
    "rpeak_polarity",
    "log_original_nodes",
)


@dataclass
class AttentionMaps:
    """The weights that one forward pass used."""

    intra_beat: list[Tensor]  # per layer, [S, heads, K, K]
    regional_gate: Tensor  # [N]
    intra_lead_gate: Tensor  # [S]
    lead_self_attn: list[Tensor]  # per layer, [B, heads, L, L]
    inter_lead_per_class: Tensor  # [B, C, L]
    lead_present: Tensor  # [B, L]


@dataclass
class ModelOutput:
    logits: Tensor
    attention: AttentionMaps | None = None


class LynxECGModel(nn.Module):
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
        beat_encoder_type: BeatEncoderType = "graph_attention",
        rhythm: RhythmSource = "handcrafted",
    ) -> None:
        hparams = {k: v for k, v in locals().items() if k not in ("self", "__class__")}
        super().__init__()
        self.hparams: dict[str, Any] = hparams
        self.num_classes = num_classes
        self.num_leads = num_leads
        node_channels = in_channels + 1 + NUM_GEOMETRY_FEATURES
        if beat_encoder_type == "pointwise":
            self.subgraph_encoder: nn.Module = PointwiseEncoder(
                node_channels,
                hidden_channels,
                beat_encoder_mlp_hidden,
                beat_encoder_layers,
                dropout,
            )
        else:
            self.subgraph_encoder = BeatGraphEncoder(
                in_channels=node_channels,
                hidden_channels=hidden_channels,
                mlp_hidden=beat_encoder_mlp_hidden,
                num_layers=beat_encoder_layers,
                edge_dim=edge_dim,
                num_heads=beat_encoder_heads,
                dropout=dropout,
                attn_dropout=beat_encoder_attn_dropout,
                layerscale_init=beat_encoder_layerscale_init,
                ffn_mult=beat_encoder_ffn_mult,
                encoder=beat_encoder_type,
            )
        self.regional_readout = RegionalReadout(hidden_channels)
        self.axial = BeatLeadTransformer(
            channels=hidden_channels,
            num_leads=num_leads,
            num_beat_features=len(BEAT_FEATURE_NAMES),
            num_heads=axial_heads,
            beat_layers=axial_layers,
            lead_layers=axial_lead_layers,
            dropout=dropout if axial_dropout is None else axial_dropout,
            rhythm=rhythm,
        )
        self.class_query_pool = ClassQueryPool(
            hidden_channels, num_classes, axial_heads, head_hidden_multiplier, head_dropout
        )

    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        edge_attr: Tensor,
        subgraph_node_batch: Tensor,
        subgraph_lead: Tensor,
        subgraph_exam: Tensor,
        batch_size: int = 1,
        *,
        node_rpeak_t: Tensor,
        beat_feat: Tensor,
        beat_rpeak_t: Tensor,
        return_attention: bool = False,
        max_lead_beats: int | None = None,
        max_beat_nodes: int | None = None,
    ) -> ModelOutput:
        """``ExamBatch.model_inputs`` builds these arguments. A subgraph is one beat in one lead."""
        num_graphs = subgraph_lead.size(0)
        geometry = node_geometry(x, node_rpeak_t, subgraph_node_batch)
        nodes, intra_beat = self.subgraph_encoder(
            torch.cat([x, node_rpeak_t.unsqueeze(-1).to(x.dtype), geometry], dim=-1),
            edge_index,
            edge_attr,
            batch=subgraph_node_batch,
            num_graphs=num_graphs,
            node_rpeak_t=node_rpeak_t,
            max_beat_nodes=max_beat_nodes,
            return_attention=return_attention,
        )
        beats, node_gate = self.regional_readout(
            nodes, node_rpeak_t, subgraph_node_batch, num_graphs
        )
        leads, present, beat_gate, lead_attention = self.axial(
            beats,
            beat_feat,
            beat_rpeak_t,
            subgraph_lead,
            subgraph_exam,
            batch_size,
            max_lead_beats,
            return_attention=return_attention,
        )
        logits, class_attention = self.class_query_pool(leads, present)
        if not return_attention:
            return ModelOutput(logits)
        attention = AttentionMaps(
            intra_beat=intra_beat,
            regional_gate=node_gate,
            intra_lead_gate=beat_gate,
            lead_self_attn=lead_attention,
            inter_lead_per_class=class_attention,
            lead_present=present,
        )
        return ModelOutput(logits, attention)
