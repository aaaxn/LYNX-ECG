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

pytestmark = pytest.mark.unit


def test_morphology_classes_have_windows_rhythm_classes_are_sentinel():
    for cls in ("1dAVb", "RBBB", "LBBB"):
        assert isinstance(CLINICAL_REGIONS[cls], RegionWindow)
    for cls in ("AF", "SB", "ST"):
        assert CLINICAL_REGIONS[cls] == RHYTHM


def test_decoy_region_window_uses_the_other_fiducial_region():
    assert decoy_region_window("1dAVb") == FIXED_QRS_WINDOW
    assert decoy_region_window("RBBB") == FIXED_PR_WINDOW
    assert decoy_region_window("LBBB") == FIXED_PR_WINDOW
    assert decoy_region_window("AF") is None


def test_region_node_mask_selects_window_around_rpeak():
    beat_r_peak_t = torch.tensor([0.3, 0.5])
    node_beat = torch.tensor([0, 0, 0, 1, 1])
    node_t = torch.tensor([0.0, 0.28, 0.40, 0.10, 0.46])
    window = RegionWindow(-0.06, 0.12)
    mask = region_node_mask(node_t, node_beat, beat_r_peak_t, window)
    assert mask.tolist() == [False, True, True, False, True]


def test_alignment_lift_above_one_when_importance_concentrates_in_region():
    region = torch.tensor([True, True, False, False, False, False, False, False, False, False])
    importance = torch.tensor([5.0, 5.0, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1])
    s = region_alignment(importance, region)
    assert isinstance(s, AlignmentScore)
    assert s.region_node_fraction == pytest.approx(0.2)
    assert s.lift > 1.0
    assert s.lift == pytest.approx((10.0 / 10.8) / 0.2, rel=1e-5)


def test_alignment_uses_importance_magnitude_not_sign():
    region = torch.tensor([True, True, False, False])
    pos = torch.tensor([3.0, 3.0, 1.0, 1.0])
    neg = torch.tensor([-3.0, -3.0, -1.0, -1.0])
    assert region_alignment(pos, region).lift == pytest.approx(region_alignment(neg, region).lift)


def test_alignment_nan_when_no_region_nodes():
    region = torch.zeros(5, dtype=torch.bool)
    s = region_alignment(torch.ones(5), region)
    assert math.isnan(s.lift)
    assert s.n_region_nodes == 0


def test_alignment_nan_when_zero_total_importance():
    region = torch.tensor([True, False, False])
    s = region_alignment(torch.zeros(3), region)
    assert math.isnan(s.lift)
    assert math.isnan(s.region_importance_fraction)


def test_expand_subgraph_scores_to_nodes():
    subgraph_scores = torch.tensor([10.0, 20.0, 30.0])
    subgraph_node_batch = torch.tensor([0, 0, 1, 1, 1, 2])
    node_scores = expand_subgraph_scores_to_nodes(subgraph_scores, subgraph_node_batch)
    assert torch.equal(node_scores, torch.tensor([10.0, 10.0, 20.0, 20.0, 20.0, 30.0]))
