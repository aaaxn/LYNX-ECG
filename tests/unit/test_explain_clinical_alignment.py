from __future__ import annotations

import math

import pytest
import torch

from explain.clinical_alignment import (
    CLINICAL_REGIONS,
    FIXED_PR_WINDOW,
    FIXED_QRS_WINDOW,
    RHYTHM,
    AlignmentScore,
    RegionWindow,
    decoy_region_window,
    expand_subgraph_scores_to_nodes,
    region_alignment,
    region_node_mask,
)
from explain.ecg_taxonomy import ECGRegion
from explain.region_intervention import RegionNodeMasks, fixed_region_masks

pytestmark = pytest.mark.unit


def test_clinical_regions_decoy_and_node_masks() -> None:
    for cls in ("1dAVb", "RBBB", "LBBB"):
        assert isinstance(CLINICAL_REGIONS[cls], RegionWindow)
    for cls in ("AF", "SB", "ST"):
        assert CLINICAL_REGIONS[cls] == RHYTHM
    assert decoy_region_window("1dAVb") == FIXED_QRS_WINDOW
    assert decoy_region_window("RBBB") == FIXED_PR_WINDOW and decoy_region_window("AF") is None

    mask = region_node_mask(
        torch.tensor([-0.30, -0.02, 0.10, -0.40, -0.04]), RegionWindow(-0.06, 0.12)
    )
    assert mask.tolist() == [False, True, True, False, True]

    t = torch.tensor([-0.40, -0.35, -0.20, -0.07, -0.06, 0.0, 0.12, 0.15, 0.30, 0.45])
    masks = fixed_region_masks(t)
    assert masks[ECGRegion.PR].tolist() == [
        False,
        True,
        True,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
    ]
    assert masks[ECGRegion.QRS].tolist() == [
        False,
        False,
        False,
        False,
        True,
        True,
        False,
        False,
        False,
        False,
    ]
    assert masks[ECGRegion.T].tolist() == [
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        True,
        True,
        False,
    ]
    assert not torch.any((masks.pr & masks.qrs) | (masks.pr & masks.t) | (masks.qrs & masks.t))
    assert torch.equal(masks.for_coalition({ECGRegion.PR, ECGRegion.QRS}), masks.pr | masks.qrs)
    with pytest.raises(ValueError, match="disjoint"):
        RegionNodeMasks(
            pr=torch.tensor([True, False]),
            qrs=torch.tensor([True, False]),
            t=torch.tensor([False, True]),
        )


def test_region_alignment_lift_edges_and_expand() -> None:
    region = torch.tensor([True, True, False, False, False, False, False, False, False, False])
    imp = torch.tensor([5.0, 5.0, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1])
    s = region_alignment(imp, region)
    assert isinstance(s, AlignmentScore) and s.region_node_fraction == pytest.approx(0.2)
    assert s.lift == pytest.approx((10.0 / 10.8) / 0.2, rel=1e-5)
    assert region_alignment(-imp, region).lift == pytest.approx(s.lift)
    assert math.isnan(region_alignment(torch.ones(5), torch.zeros(5, dtype=torch.bool)).lift)
    assert math.isnan(region_alignment(torch.zeros(3), torch.tensor([True, False, False])).lift)
    expanded = expand_subgraph_scores_to_nodes(
        torch.tensor([10.0, 20.0, 30.0]), torch.tensor([0, 0, 1, 1, 1, 2])
    )
    assert torch.equal(expanded, torch.tensor([10.0, 10.0, 20.0, 20.0, 20.0, 30.0]))
