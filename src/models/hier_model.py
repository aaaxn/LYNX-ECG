from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn

from config.vocabulary import BeatEncoder
from models.axial import (
    EXTENDED_REGION_WINDOWS_S,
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
from models.subgraph_encoder import SubgraphEncoder
from training.beat_timing import BEAT_FEATURE_NAMES


@dataclass
class AttentionMaps:
    """Faithful attention surfaced from one forward pass.

    Fields (``B`` exams, ``L`` leads, ``N`` subgraphs = beats across leads):

    - ``inter_lead`` ``[B, L]``: mean of ``inter_lead_per_class`` over classes.
      Weights sum to 1 over an exam's present leads; absent leads are 0.
    - ``inter_lead_per_class`` ``[B, C, L]``: lead weights of each class query.
    - ``lead_present`` ``[B, L]`` bool: which ``(exam, lead)`` slots received any
      subgraph.
    - ``intra_lead_gate`` ``[N]``: attentional-pool gate weight per subgraph
      within its ``(exam, lead)`` group.
    - ``supergraph``: empty list kept for explanation call-site compatibility.
    - ``subgraph_exam`` / ``subgraph_lead`` ``[N]``: index tensors mapping
      ``intra_lead_gate`` back to ``(exam, lead)``.
    - ``intra_beat``: for ``beat_encoder='graph_gps'``, one ``[N, heads, K, K]``
      tensor per layer giving intra-beat node-to-node attention weights; ``None``
      for ``beat_encoder='gine'``.
    """

    inter_lead: torch.Tensor
    lead_present: torch.Tensor
    intra_lead_gate: torch.Tensor
    subgraph_exam: torch.Tensor
    subgraph_lead: torch.Tensor
    inter_lead_per_class: torch.Tensor | None = None
    intra_beat: list[torch.Tensor] | None = None
    supergraph: list[tuple[torch.Tensor, torch.Tensor]] = field(default_factory=list)


@dataclass
class ModelOutput:
    logits: torch.Tensor
    attention: AttentionMaps | None = None


class LynxECGModel(nn.Module):
    """End-to-end hierarchical model for multi-label ECG classification.

    Phase 1 embeds each beat visibility graph (``BeatGraphGPS`` or ``SubgraphEncoder``)
    and pools nodes into one beat vector. Phase 2 and Phase 3 run ``BeatLeadTransformer``
    over beats per lead and across the 12 leads, followed by ``ClassQueryPool``.
    The constructor arguments are captured verbatim in ``self.hparams``.
    """

    def __init__(
        self,
        num_classes: int,
        num_leads: int = 12,
        in_channels: int = 2,
        edge_dim: int = 2,
        hidden_channels: int = 128,
        beat_encoder: BeatEncoder = "graph_gps",
        beat_encoder_layers: int = 3,
        beat_encoder_mlp_hidden: int = 256,
        beat_encoder_heads: int = 4,
        dropout: float = 0.10,
        head_hidden_multiplier: float = 0.5,
        head_dropout: float = 0.04,
        node_rpeak_time: bool = True,
        phase1_readout: str = "regional_v2",
        axial_layers: int = 2,
        axial_lead_layers: int = 1,
        axial_heads: int = 4,
        axial_dropout: float | None = None,
        node_geom_features: bool | None = None,
        beat_encoder_attn_dropout: float | None = None,
        beat_encoder_layerscale_init: float | None = None,
        beat_encoder_ffn_mult: float | None = None,
        global_rhythm_features: bool | None = None,
    ) -> None:
        hparams = {k: v for k, v in locals().items() if k not in ("self", "__class__")}
        super().__init__()
        self.hparams: dict[str, Any] = hparams
        self.num_classes = num_classes
        self.num_leads = num_leads
        self.hidden_channels = hidden_channels
        self.node_rpeak_time = node_rpeak_time
        self.node_geom_features = bool(node_geom_features)
        self.beat_timing = True
        eff_in_channels = (
            in_channels
            + int(node_rpeak_time)
            + (NODE_GEOM_FEATURE_DIM if self.node_geom_features else 0)
        )
        self.subgraph_encoder: SubgraphEncoder | BeatGraphGPS
        if beat_encoder == "graph_gps":
            self.subgraph_encoder = BeatGraphGPS(
                in_channels=eff_in_channels,
                hidden_channels=hidden_channels,
                mlp_hidden=beat_encoder_mlp_hidden,
                num_layers=beat_encoder_layers,
                edge_dim=edge_dim,
                num_heads=beat_encoder_heads,
                dropout=dropout,
                attn_dropout=beat_encoder_attn_dropout,
                layerscale_init=(
                    0.1 if beat_encoder_layerscale_init is None else beat_encoder_layerscale_init
                ),
                ffn_mult=2.0 if beat_encoder_ffn_mult is None else beat_encoder_ffn_mult,
            )
        else:
            self.subgraph_encoder = SubgraphEncoder(
                in_channels=eff_in_channels,
                hidden_channels=hidden_channels,
                mlp_hidden=beat_encoder_mlp_hidden,
                num_layers=beat_encoder_layers,
                edge_dim=edge_dim,
                dropout=dropout,
                encoder=beat_encoder,
            )
        if phase1_readout == "regional":
            self.regional_readout: RegionalReadout | None = RegionalReadout(
                hidden_channels, windows=REGION_WINDOWS_S
            )
        elif phase1_readout == "regional_v2":
            self.regional_readout = RegionalReadout(
                hidden_channels, windows=EXTENDED_REGION_WINDOWS_S
            )
        elif phase1_readout == "mean":
            self.regional_readout = None
        else:
            raise ValueError(f"unsupported phase1_readout: {phase1_readout!r}")

        self.axial = BeatLeadTransformer(
            hidden_channels=hidden_channels,
            num_leads=num_leads,
            num_beat_features=len(BEAT_FEATURE_NAMES),
            num_heads=axial_heads,
            beat_layers=axial_layers,
            lead_layers=axial_lead_layers,
            dropout=dropout if axial_dropout is None else axial_dropout,
            global_rhythm_features=bool(global_rhythm_features),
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
        super_edge_index: torch.Tensor | None = None,
        super_edge_step: torch.Tensor | None = None,
        subgraph_lead: torch.Tensor | None = None,
        subgraph_exam: torch.Tensor | None = None,
        batch_size: int = 1,
        subgraph_beat: torch.Tensor | None = None,
        return_attention: bool = False,
        node_rpeak_t: torch.Tensor | None = None,
        beat_feat: torch.Tensor | None = None,
        beat_rpeak_t: torch.Tensor | None = None,
        max_lead_beats: int | None = None,
        max_beat_nodes: int | None = None,
    ) -> ModelOutput:
        """Run the full hierarchy and return :class:`ModelOutput`."""
        del super_edge_index, super_edge_step, subgraph_beat
        if subgraph_lead is None or subgraph_exam is None:
            raise ValueError("subgraph_lead and subgraph_exam are required")
        if node_rpeak_t is None or beat_feat is None or beat_rpeak_t is None:
            raise ValueError("this model needs the beat timing inputs of the loader")
        num_subgraphs = subgraph_lead.size(0)
        node_in = x
        if self.node_rpeak_time:
            node_in = torch.cat([node_in, node_rpeak_t.unsqueeze(-1).to(x.dtype)], dim=-1)
        if self.node_geom_features:
            geom = compute_node_geom_features(x, node_rpeak_t, subgraph_node_batch)
            node_in = torch.cat([node_in, geom], dim=-1)

        intra_beat_attn: list[torch.Tensor] | None = None
        if isinstance(self.subgraph_encoder, BeatGraphGPS):
            if self.regional_readout is not None:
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
                subgraph_emb = self.regional_readout(
                    nodes, node_rpeak_t, subgraph_node_batch, num_subgraphs
                )
            else:
                subgraph_emb, intra_beat_attn = self.subgraph_encoder(
                    node_in,
                    edge_index,
                    edge_attr,
                    subgraph_node_batch,
                    num_subgraphs=num_subgraphs,
                    node_rpeak_t=node_rpeak_t,
                    node_y=x[:, 0],
                    return_attention=return_attention,
                    max_beat_nodes=max_beat_nodes,
                )
        elif self.regional_readout is not None:
            nodes = self.subgraph_encoder.node_embeddings(node_in, edge_index, edge_attr)
            subgraph_emb = self.regional_readout(
                nodes, node_rpeak_t, subgraph_node_batch, num_subgraphs
            )
        else:
            subgraph_emb = self.subgraph_encoder(
                node_in, edge_index, edge_attr, subgraph_node_batch, num_subgraphs=num_subgraphs
            )

        lead_emb, lead_present, intra_gate = self.axial(
            subgraph_emb,
            beat_feat,
            beat_rpeak_t,
            subgraph_lead,
            subgraph_exam,
            batch_size,
            max_len=max_lead_beats,
        )

        logits, per_class = self.class_query_pool(lead_emb, lead_present)
        inter_weights = per_class.mean(dim=1)

        attention: AttentionMaps | None = None
        if return_attention:
            attention = AttentionMaps(
                inter_lead=inter_weights,
                lead_present=lead_present,
                intra_lead_gate=intra_gate,
                subgraph_exam=subgraph_exam,
                subgraph_lead=subgraph_lead,
                inter_lead_per_class=per_class,
                intra_beat=intra_beat_attn,
            )

        return ModelOutput(
            logits=logits,
            attention=attention,
        )
