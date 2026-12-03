"""Visibility-graph construction.

Schema invariants enforced here:

- ``edge_index`` values are **local** node indices (``0..K-1``); the writer
  is responsible for the storage dtype (int16 in the current contract).
- Edges are stored with ``edge_index[0, k] < edge_index[1, k]`` (``src < dst``).
- No duplicate edges within a single graph.

Edge attributes are not computed at build time; they are
derived at load time by :mod:`dataset.edge_attrs`.
"""

from __future__ import annotations

import numpy as np
from ts2vg import HorizontalVG, NaturalVG

_KEY_STRIDE: int = 2**32
_MAX_SAFE_INDEX: int = 2**31 - 1


def build_visibility_graph(
    y: np.ndarray, graph_type: str = "natural", x: np.ndarray | None = None
) -> np.ndarray:
    """Build a visibility graph and return ``edge_index`` shape ``[2, E]``.

    ``x`` gives the node x-coordinates for the visibility criterion. ``None``
    means uniform spacing (ts2vg default: ``0, 1, 2, ...``); pass the nodes'
    real times when they are non-uniformly spaced (e.g. after node reduction)
    so the line-of-sight geometry matches the actual series. ``x`` must be
    strictly increasing and the same length as ``y``. Only ``"natural"``
    graphs are sensitive to ``x``; the horizontal criterion depends on node
    order alone.

    The output is sorted lexicographically by ``(src, dst)``, with
    ``src < dst`` and no duplicates.
    """
    if graph_type == "natural":
        vg = NaturalVG()
    elif graph_type == "horizontal":
        vg = HorizontalVG()
    else:
        raise ValueError(f"Unknown graph_type={graph_type!r}; expected 'natural' or 'horizontal'")
    sig = np.ascontiguousarray(np.asarray(y, dtype=np.float64).reshape(-1))
    if x is None:
        vg.build(sig)
    else:
        xs = np.ascontiguousarray(np.asarray(x, dtype=np.float64).reshape(-1))
        if xs.size != sig.size:
            raise ValueError(f"x has {xs.size} entries but y has {sig.size}")
        if xs.size > 1 and not np.all(np.diff(xs) > 0):
            raise ValueError("x must be strictly increasing")
        vg.build(sig, xs=xs)
    edges = vg.edges or []
    if not edges:
        return np.empty((2, 0), dtype=np.int64)
    arr = np.asarray(edges, dtype=np.int64)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"ts2vg returned edges with unexpected shape {arr.shape}; expected (E, 2)")
    src = np.minimum(arr[:, 0], arr[:, 1])
    dst = np.maximum(arr[:, 0], arr[:, 1])

    max_idx = int(max(src.max(), dst.max()))
    if max_idx > _MAX_SAFE_INDEX:
        raise ValueError(
            f"Node index {max_idx} exceeds the safe encoding limit of {_MAX_SAFE_INDEX}. "
            "Cannot encode (src, dst) pair into a single int64 without corrupting key order."
        )
    keys = src * np.int64(_KEY_STRIDE) + dst
    keys = np.unique(keys)
    src_out = keys // np.int64(_KEY_STRIDE)
    dst_out = keys % np.int64(_KEY_STRIDE)

    keep = src_out < dst_out
    src_out = src_out[keep]
    dst_out = dst_out[keep]

    result = np.empty((2, len(src_out)), dtype=np.int64)
    result[0] = src_out
    result[1] = dst_out
    return np.ascontiguousarray(result)
