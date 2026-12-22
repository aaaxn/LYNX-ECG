"""Per-exam amplitude normalization for gain-invariant node features."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

P95_QUANTILE = 0.95


class DegenerateAmplitudeError(ValueError):
    """An exam's amplitude scale is zero or non-finite."""


def p95_lead_median_scale(signal: np.ndarray, graph_leads: Sequence[int]) -> float | None:
    """Return the per-exam median-over-leads 95th percentile of ``|signal|``, or ``None``."""
    if signal.ndim != 2:
        raise ValueError(f"signal must be [n_leads, n_samples], got {signal.shape}")
    leads = [int(lead) for lead in graph_leads if 0 <= int(lead) < signal.shape[0]]
    if not leads:
        return None
    scale = float(
        np.median(np.quantile(np.abs(signal[leads].astype(np.float64)), P95_QUANTILE, axis=1))
    )
    if not np.isfinite(scale) or scale <= 0.0:
        raise DegenerateAmplitudeError(f"degenerate amplitude scale {scale!r} over leads {leads}")
    return scale
