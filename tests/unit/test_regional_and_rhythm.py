from __future__ import annotations

import math

import pytest
import torch

from models.axial import (
    EXTENDED_REGION_WINDOWS_S,
    GLOBAL_RHYTHM_FEATURE_DIM,
    RegionalReadout,
    compute_global_rhythm_features,
)

pytestmark = pytest.mark.unit


def test_regional_v2_distinguishes_long_pr_from_normal_pr() -> None:
    torch.manual_seed(0)
    ro = RegionalReadout(16, windows=EXTENDED_REGION_WINDOWS_S)
    assert ro.proj.in_features == (4 + 2) * 16
    h = torch.ones((4, 16))
    t = torch.tensor([-0.32, 0.0, -0.14, 0.0])
    batch = torch.tensor([0, 0, 1, 1], dtype=torch.long)
    out = ro(h, t, batch, num_subgraphs=2)
    assert out.shape == (2, 16)
    assert torch.isfinite(out).all()
    assert not torch.allclose(out[0], out[1])


def test_compute_global_rhythm_features_sb_st_af_and_edge_cases() -> None:
    times = torch.zeros((4, 2, 5))
    valid = torch.zeros((4, 2, 5), dtype=torch.bool)
    lead_present = torch.ones((4, 2), dtype=torch.bool)

    for lead in range(2):
        times[0, lead, :5] = torch.tensor([0.5, 1.8333, 3.1667, 4.5, 5.8333])
        valid[0, lead, :5] = True
        times[1, lead, :5] = torch.tensor([0.5, 1.0, 1.5, 2.0, 2.5])
        valid[1, lead, :5] = True
        times[2, lead, :5] = torch.tensor([0.5, 0.9, 1.8, 2.3, 3.4])
        valid[2, lead, :5] = True
        times[3, lead, 0] = 0.5
        valid[3, lead, 0] = True
    lead_present[3, 1] = False
    valid[3, 1, :] = False

    feats = compute_global_rhythm_features(
        times.view(8, 5), valid.view(8, 5), lead_present, batch_size=4, num_leads=2
    )
    assert feats.shape == (4, GLOBAL_RHYTHM_FEATURE_DIM)
    assert torch.isfinite(feats).all()
    assert math.isclose(feats[0, 1].item(), 0.45, rel_tol=0.02)
    assert math.isclose(feats[1, 1].item(), 1.20, rel_tol=0.02)
    assert feats[3, 1].item() == 0.0
    assert feats[0, 4].item() < 1e-3 and feats[1, 4].item() < 1e-3
    assert feats[2, 4].item() > 0.30 and feats[2, 5].item() > 0.30
    f1 = compute_global_rhythm_features(
        times[:, :, :1].reshape(8, 1), valid[:, :, :1].reshape(8, 1), lead_present, 4, 2
    )
    assert f1.shape == (4, GLOBAL_RHYTHM_FEATURE_DIM) and torch.isfinite(f1).all()
