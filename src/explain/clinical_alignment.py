from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch

from explain.ecg_taxonomy import EXPECTED_REGION, ECGRegion

RHYTHM: Literal["rhythm"] = "rhythm"


@dataclass(frozen=True)
class RegionWindow:
    """Half-open time window ``[lo, hi)`` relative to a beat's R peak, in seconds."""

    lo: float
    hi: float

    def __post_init__(self) -> None:
        if self.lo >= self.hi:
            raise ValueError(f"RegionWindow requires lo < hi, got lo={self.lo}, hi={self.hi}")


FIXED_PR_WINDOW = RegionWindow(-0.35, -0.07)
FIXED_QRS_WINDOW = RegionWindow(-0.06, 0.12)
FIXED_T_WINDOW = RegionWindow(0.15, 0.45)

_MORPHOLOGY_WINDOWS: dict[ECGRegion, RegionWindow] = {
    ECGRegion.PR: FIXED_PR_WINDOW,
    ECGRegion.QRS: FIXED_QRS_WINDOW,
    ECGRegion.T: FIXED_T_WINDOW,
}

_DECOY_REGION: dict[ECGRegion, ECGRegion] = {
    ECGRegion.PR: ECGRegion.QRS,
    ECGRegion.QRS: ECGRegion.PR,
}

CLINICAL_REGIONS: dict[str, RegionWindow | Literal["rhythm"]] = {
    **{name: _MORPHOLOGY_WINDOWS[region] for name, region in EXPECTED_REGION.items()},
    "AF": RHYTHM,
    "SB": RHYTHM,
    "ST": RHYTHM,
}


def region_window(class_name: str) -> RegionWindow | None:
    """Return the fiducial R-relative window for ``class_name``, or ``None`` for rhythm classes."""
    spec = CLINICAL_REGIONS.get(class_name)
    return spec if isinstance(spec, RegionWindow) else None


def decoy_region_window(class_name: str) -> RegionWindow | None:
    expected = EXPECTED_REGION.get(class_name)
    if expected is None:
        return None
    return _MORPHOLOGY_WINDOWS[_DECOY_REGION[expected]]


@dataclass(frozen=True)
class AlignmentScore:
    """Concentration of node importance inside a class's fiducial R-relative window."""

    lift: float
    region_importance_fraction: float
    region_node_fraction: float
    n_region_nodes: int
    n_nodes: int


def region_node_mask(node_rpeak_t: torch.Tensor, window: RegionWindow) -> torch.Tensor:
    """Return boolean mask of nodes whose R-relative time falls in ``[window.lo, window.hi)``."""
    if node_rpeak_t.ndim != 1:
        raise ValueError(f"node_rpeak_t must be 1-D, got {tuple(node_rpeak_t.shape)}")
    return (node_rpeak_t >= window.lo) & (node_rpeak_t < window.hi)


def region_alignment(importance: torch.Tensor, region_mask: torch.Tensor) -> AlignmentScore:
    """Lift of ``|importance|`` mass inside ``region_mask`` vs the region's share of nodes."""
    if importance.shape != region_mask.shape:
        raise ValueError(
            f"importance {tuple(importance.shape)} and region_mask "
            f"{tuple(region_mask.shape)} must match"
        )
    if region_mask.dtype != torch.bool:
        raise ValueError(f"region_mask must be bool, got {region_mask.dtype}")

    mag = importance.abs()
    n_nodes = mag.numel()
    n_region = int(region_mask.sum())
    total = float(mag.sum())
    region_total = float(mag[region_mask].sum())

    region_node_fraction = (n_region / n_nodes) if n_nodes else float("nan")
    region_importance_fraction = (region_total / total) if total > 0 else float("nan")
    lift = (
        float("nan")
        if n_region == 0 or total == 0
        else region_importance_fraction / region_node_fraction
    )
    return AlignmentScore(
        lift=lift,
        region_importance_fraction=region_importance_fraction,
        region_node_fraction=region_node_fraction,
        n_region_nodes=n_region,
        n_nodes=n_nodes,
    )


def expand_subgraph_scores_to_nodes(
    subgraph_scores: torch.Tensor, subgraph_node_batch: torch.Tensor
) -> torch.Tensor:
    if subgraph_scores.dim() != 1:
        raise ValueError(f"subgraph_scores must be 1-D, got shape {tuple(subgraph_scores.shape)}")
    num_subgraphs = int(subgraph_node_batch.max()) + 1 if subgraph_node_batch.numel() else 0
    if subgraph_scores.numel() != num_subgraphs:
        raise ValueError(
            f"subgraph_scores has {subgraph_scores.numel()} entries but "
            f"subgraph_node_batch implies {num_subgraphs} subgraphs"
        )
    return subgraph_scores[subgraph_node_batch]
