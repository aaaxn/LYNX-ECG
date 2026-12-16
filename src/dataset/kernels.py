"""Compiled Numba kernels and shared codes for the compact_nodes_v2 build."""

from __future__ import annotations

import numpy as np
from numba import njit

BEAT_KEPT = 0
BEAT_TOO_FEW_SAMPLES = 1
BEAT_NAN_OR_INF = 2
BEAT_DURATION_OUT_OF_RANGE = 3
BEAT_FLAT_AMPLITUDE = 4
BEAT_ANCHOR_OUT_OF_BOUNDS = 5
BEAT_PIP_INVALID_OUTPUT = 6

FEATURE_AMPLITUDE = 0
FEATURE_T_NORM_BEAT = 1
FEATURE_DT_CONSECUTIVE = 2


@njit(cache=True)
def sosfilt_rows(sos: np.ndarray, x: np.ndarray, zi: np.ndarray) -> None:
    """Filter each row of ``x`` in place through second-order sections."""
    n_sections = sos.shape[0]
    for i in range(x.shape[0]):
        for n in range(x.shape[1]):
            x_cur = x[i, n]
            for s in range(n_sections):
                x_new = sos[s, 0] * x_cur + zi[i, s, 0]
                zi[i, s, 0] = sos[s, 1] * x_cur - sos[s, 4] * x_new + zi[i, s, 1]
                zi[i, s, 1] = sos[s, 2] * x_cur - sos[s, 5] * x_new
                x_cur = x_new
            x[i, n] = x_cur


@njit(cache=True)
def fill_node_features(
    out: np.ndarray,
    amplitude: np.ndarray,
    node_t: np.ndarray,
    beat_duration_sec: float,
    features: np.ndarray,
) -> None:
    """Write node features of one beat into ``out`` ``[n_nodes, len(features)]``."""
    k_nodes = node_t.size
    denom = np.float32(beat_duration_sec if beat_duration_sec > 1e-12 else 1.0)
    for c in range(features.size):
        feature = features[c]
        for k in range(k_nodes):
            if feature == FEATURE_AMPLITUDE:
                out[k, c] = amplitude[k]
            elif feature == FEATURE_T_NORM_BEAT:
                out[k, c] = node_t[k] / denom
            elif k < k_nodes - 1:
                out[k, c] = node_t[k + 1] - node_t[k]
            else:
                out[k, c] = np.float32(0.0)
