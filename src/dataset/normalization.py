"""Per-exam amplitude normalization for gain-invariant node features."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

P95_QUANTILE = 0.95


class DegenerateAmplitudeError(ValueError):
    """An exam's amplitude scale is zero or non-finite (e.g. a flat record)."""


def p95_lead_median_scale(signal: np.ndarray, graph_leads: Sequence[int]) -> float | None:
    """Return the ``p95_lead_median`` per-exam amplitude scale, or ``None``."""
    if signal.ndim != 2:
        raise ValueError(f"signal must be [n_leads, n_samples], got shape {signal.shape}")
    n_leads = signal.shape[0]
    leads = [int(lead) for lead in graph_leads if 0 <= int(lead) < n_leads]
    if not leads:
        return None
    per_lead_p95 = np.quantile(np.abs(signal[leads].astype(np.float64)), P95_QUANTILE, axis=1)
    scale = float(np.median(per_lead_p95))
    if not np.isfinite(scale) or scale <= 0.0:
        raise DegenerateAmplitudeError(
            f"per-exam amplitude scale is degenerate ({scale!r}); "
            f"signal is flat or non-finite over graph_leads={leads}"
        )
    return scale


def normalize_amplitude(
    signal: np.ndarray, graph_leads: Sequence[int], *, method: str
) -> np.ndarray:
    """Return ``signal`` divided by its per-exam scale (float32)."""
    if method == "p95_lead_median":
        scale = p95_lead_median_scale(signal, graph_leads)
    else:
        raise ValueError(f"unknown amplitude normalization method: {method!r}")
    if scale is None:
        return signal.astype(np.float32, copy=False)
    return (signal / scale).astype(np.float32, copy=False)
