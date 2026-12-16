"""Per-beat node-reduction algorithms.

All reducers return ``np.ndarray[int64]`` containing **local** indices into
the input beat (0..n-1), sorted and unique. Local indices are translated
to exam-absolute samples by the writer using ``graph_start_sample[g]``.

Methods:

- :func:`reduce_none`. Keep every sample.
- :func:`reduce_uniform`. ``round(linspace(0, n-1, K))``. Endpoints preserved
  by construction. Does **not** preserve R-peak.

These are the raw selection algorithms. Method dispatch, config wiring, the
lead-level pre-pass, and per-beat QC live in :mod:`dataset.reduction` (the
:class:`~dataset.reduction.BeatReducer` strategies). The turning-points
selection runs per lead in :func:`dataset.kernels.lead_turning_points`.
"""

from __future__ import annotations

import numpy as np


def reduce_none(y: np.ndarray) -> np.ndarray:
    """Keep all samples. Returns ``arange(n)``."""
    n = int(np.asarray(y).shape[0])
    return np.arange(n, dtype=np.int64)


def reduce_uniform(y: np.ndarray, target_nodes: int) -> np.ndarray:
    """``round(linspace(0, n-1, K))`` with endpoints kept."""
    if target_nodes <= 0:
        raise ValueError(f"target_nodes must be > 0, got {target_nodes}")
    n = int(np.asarray(y).shape[0])
    if n <= target_nodes:
        return np.arange(n, dtype=np.int64)
    raw = np.linspace(0.0, float(n - 1), target_nodes)
    idx = np.round(raw).astype(np.int64)
    return np.unique(idx)
