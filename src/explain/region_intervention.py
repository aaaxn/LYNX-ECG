from __future__ import annotations

from collections.abc import Set
from dataclasses import dataclass

import torch

from explain.clinical_alignment import (
    FIXED_PR_WINDOW,
    FIXED_QRS_WINDOW,
    FIXED_T_WINDOW,
    region_node_mask,
)
from explain.ecg_taxonomy import ECGRegion


@dataclass(frozen=True)
class RegionNodeMasks:
    """Disjoint boolean node masks for the PR, QRS, and T R-relative windows."""

    pr: torch.Tensor
    qrs: torch.Tensor
    t: torch.Tensor

    def __post_init__(self) -> None:
        if self.pr.shape != self.qrs.shape or self.pr.shape != self.t.shape:
            raise ValueError("PR, QRS, and T node masks must share one shape")
        if any(mask.dtype != torch.bool for mask in (self.pr, self.qrs, self.t)):
            raise ValueError("PR, QRS, and T node masks must be bool")
        if not (self.pr.device == self.qrs.device == self.t.device):
            raise ValueError("PR, QRS, and T node masks must be on the same device")
        if torch.any((self.pr & self.qrs) | (self.pr & self.t) | (self.qrs & self.t)):
            raise ValueError("PR, QRS, and T node masks must be disjoint")

    def __getitem__(self, region: ECGRegion) -> torch.Tensor:
        if region is ECGRegion.PR:
            return self.pr
        if region is ECGRegion.QRS:
            return self.qrs
        if region is ECGRegion.T:
            return self.t
        raise KeyError(region)

    def for_coalition(self, regions: Set[ECGRegion]) -> torch.Tensor:
        coalition = torch.zeros_like(self.pr)
        for region in regions:
            coalition |= self[region]
        return coalition


def fixed_region_masks(node_rpeak_t: torch.Tensor) -> RegionNodeMasks:
    """Build disjoint PR, QRS, and T masks from the fixed clinical evaluation windows."""
    if node_rpeak_t.ndim != 1 or not node_rpeak_t.is_floating_point():
        raise ValueError("node_rpeak_t must be a 1-D floating-point tensor")
    return RegionNodeMasks(
        pr=region_node_mask(node_rpeak_t, FIXED_PR_WINDOW),
        qrs=region_node_mask(node_rpeak_t, FIXED_QRS_WINDOW),
        t=region_node_mask(node_rpeak_t, FIXED_T_WINDOW),
    )
