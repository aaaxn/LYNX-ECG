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

from dataset.kernels import visibility_edges


def build_visibility_graph(y: np.ndarray) -> np.ndarray:
    """Build a natural visibility graph and return ``edge_index`` shape ``[2, E]``.

    Node ``k`` has the x-coordinate ``k`` (the ts2vg default).

    The output is sorted lexicographically by ``(src, dst)``, with
    ``src < dst`` and no duplicates. It equals the edge set of
    ``ts2vg.NaturalVG`` (see :mod:`dataset.kernels`).
    """
    sig = np.ascontiguousarray(np.asarray(y, dtype=np.float64).reshape(-1))
    return visibility_edges(sig)
