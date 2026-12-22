"""The PR, QRS and T windows around each R peak, the classes they explain, and the lead names."""

from __future__ import annotations

import torch

REGION_ORDER = ("pr", "qrs", "t")
# Half-open [lo, hi) windows in seconds from the R peak.
REGION_WINDOWS = {"pr": (-0.35, -0.07), "qrs": (-0.06, 0.12), "t": (0.15, 0.45)}
EXPECTED_REGION = {"1dAVb": "pr", "RBBB": "qrs", "LBBB": "qrs"}
LEAD_NAMES = ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")


def region_masks(node_rpeak_t: torch.Tensor) -> dict[str, torch.Tensor]:
    """Disjoint node masks of the three windows."""
    return {
        region: (node_rpeak_t >= lo) & (node_rpeak_t < hi)
        for region, (lo, hi) in REGION_WINDOWS.items()
    }


def region_lift(importance: torch.Tensor, mask: torch.Tensor) -> float:
    """Share of ``|importance|`` inside ``mask`` over the share of nodes inside it."""
    magnitude = importance.abs()
    total, inside = float(magnitude.sum()), int(mask.sum())
    if inside == 0 or total == 0:
        return float("nan")
    return float(magnitude[mask].sum()) / total / (inside / magnitude.numel())
