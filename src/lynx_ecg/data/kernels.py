"""Compiled signal-filter kernel and shared node-feature codes."""

from __future__ import annotations

import numpy as np
from numba import njit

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
