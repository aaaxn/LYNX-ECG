"""Configurable encoder for per-beat graph subgraphs."""

from __future__ import annotations

import torch
import torch.nn as nn
from torch_geometric.nn import GATv2Conv, GCNConv, GINConv, GINEConv, global_mean_pool

from config.vocabulary import BeatEncoder


def kernels_support(hidden_channels: int, mlp_hidden: int, edge_dim: int) -> bool:
    """Sizes that :mod:`models.gine_block` can run.

    Kernel tensors need power-of-two sizes, and the matrix product needs at least 16.
    The message kernels read two attributes for each edge.
    """
    sizes = (hidden_channels, mlp_hidden)
    return edge_dim == 2 and all(n >= 16 and n & (n - 1) == 0 for n in sizes)


class SubgraphEncoder(nn.Module):
    """Message-passing stack followed by global mean pool per subgraph.

    All encoder variants share the same post-LN residual block:
    ``norm(h + dropout(conv(h)))``. GINE consumes ``edge_attr``; the node-only
    GCN, GIN, and GATv2 variants accept it as part of the common forward
    contract but intentionally ignore it. ``edge_index`` is passed through
    unchanged, leaving each PyG operator's canonical self-message semantics
    intact.

    A GINE encoder on CUDA whose sizes pass :func:`kernels_support` runs each
    block in the kernels of :mod:`models.gine_block`. All other encoders, sizes
    and devices run the PyG modules.
    """

    def __init__(
        self,
        in_channels: int = 2,
        hidden_channels: int = 128,
        mlp_hidden: int = 256,
        num_layers: int = 3,
        edge_dim: int = 2,
        dropout: float = 0.10,
        encoder: BeatEncoder = "gine",
        num_heads: int = 4,
    ) -> None:
        super().__init__()
        if in_channels <= 0:
            raise ValueError(f"in_channels must be > 0, got {in_channels}")
        if hidden_channels <= 0:
            raise ValueError(f"hidden_channels must be > 0, got {hidden_channels}")
        if mlp_hidden <= 0:
            raise ValueError(f"mlp_hidden must be > 0, got {mlp_hidden}")
        if num_layers <= 0:
            raise ValueError(f"num_layers must be > 0, got {num_layers}")
        if num_heads <= 0:
            raise ValueError(f"num_heads must be > 0, got {num_heads}")
        if encoder not in ("gine", "gcn", "gin", "gatv2"):
            raise ValueError(f"unsupported encoder: {encoder!r}")
        if encoder == "gatv2" and hidden_channels % num_heads != 0:
            raise ValueError(
                f"hidden_channels ({hidden_channels}) must be divisible by "
                f"num_heads ({num_heads}) for encoder='gatv2'"
            )

        self.input_proj = nn.Linear(in_channels, hidden_channels)
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in range(num_layers):
            if encoder in ("gine", "gin"):
                mlp = nn.Sequential(
                    nn.Linear(hidden_channels, mlp_hidden),
                    nn.ReLU(),
                    nn.Linear(mlp_hidden, hidden_channels),
                )
                conv: nn.Module
                if encoder == "gine":
                    conv = GINEConv(mlp, train_eps=True, edge_dim=edge_dim)
                else:
                    conv = GINConv(mlp, train_eps=True)
            elif encoder == "gcn":
                conv = GCNConv(hidden_channels, hidden_channels)
            else:
                conv = GATv2Conv(
                    hidden_channels,
                    hidden_channels // num_heads,
                    heads=num_heads,
                    concat=True,
                )
            self.convs.append(conv)
            self.norms.append(nn.LayerNorm(hidden_channels))
        self.dropout = nn.Dropout(dropout)
        self.hidden_channels = hidden_channels
        self.encoder = encoder
        self.cuda_kernels = encoder == "gine" and kernels_support(
            hidden_channels, mlp_hidden, edge_dim
        )

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        batch: torch.Tensor,
        num_subgraphs: int,
    ) -> torch.Tensor:
        h = self.input_proj(x)
        if self.cuda_kernels and x.is_cuda:
            # Triton has wheels for Linux only, so only this path imports the kernels.
            from models import gine_block

            if edge_attr.requires_grad:
                raise NotImplementedError("the GINE kernels give no gradient for edge_attr")
            graph = gine_block.build_message_graph(edge_index, edge_attr, x.size(0))
            drop_p = self.dropout.p if self.training else 0.0
            for conv, norm in zip(self.convs, self.norms, strict=True):
                h = gine_block.gine_block(
                    h, graph, conv.lin, conv.eps, conv.nn[0], conv.nn[2], norm, drop_p
                )
            return global_mean_pool(h, batch, size=num_subgraphs)
        for conv, norm in zip(self.convs, self.norms, strict=True):
            if self.encoder == "gine":
                h_out = conv(h, edge_index, edge_attr=edge_attr)
            else:
                h_out = conv(h, edge_index)
            h = norm(h + self.dropout(h_out))
        return global_mean_pool(h, batch, size=num_subgraphs)
