"""Unit tests for :mod:`training.focal_loss`.

Covers :func:`focal_loss_with_logits` -- the binary-multi-label focal-loss
helper used as an alternative to ``nn.BCEWithLogitsLoss``. We assert the
contract piece by piece (gamma=0 reduces to BCE, the modulating factor
matches the textbook formula, scalar and per-class alpha, validation).

All tests are pure CPU tensor math, no dataset / DDP.
"""

from __future__ import annotations

import pytest
import torch
from torch import nn

from training.focal_loss import focal_loss_with_logits

pytestmark = pytest.mark.unit


class TestFocalReducesToBCE:
    def test_gamma_zero_no_alpha_equals_bce(self):
        torch.manual_seed(0)
        logits = torch.randn(4, 6, dtype=torch.float64) * 2
        target = torch.bernoulli(torch.full_like(logits, 0.3))
        bce = nn.BCEWithLogitsLoss(reduction="none")(logits, target)
        focal = focal_loss_with_logits(logits, target, gamma=0.0, alpha=None, reduction="none")
        torch.testing.assert_close(focal, bce, rtol=1e-7, atol=1e-9)


class TestFocalModulatingFactor:
    def test_gamma_two_matches_textbook_formula(self):
        torch.manual_seed(1)
        logits = torch.randn(3, 5, dtype=torch.float64) * 1.5
        target = torch.bernoulli(torch.full_like(logits, 0.4))
        p = torch.sigmoid(logits)
        p_t = p * target + (1.0 - p) * (1.0 - target)
        modulating = (1.0 - p_t).pow(2.0)
        bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, target, reduction="none")
        expected = modulating * bce
        focal = focal_loss_with_logits(logits, target, gamma=2.0, reduction="none")
        torch.testing.assert_close(focal, expected, rtol=1e-7, atol=1e-9)


class TestFocalAlpha:
    def test_scalar_alpha_weights_positives_only(self):
        torch.manual_seed(2)
        logits = torch.randn(4, 3, dtype=torch.float64)
        target = torch.bernoulli(torch.full_like(logits, 0.5))
        alpha = 0.25
        p = torch.sigmoid(logits)
        p_t = p * target + (1.0 - p) * (1.0 - target)
        modulating = (1.0 - p_t).pow(2.0)
        bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, target, reduction="none")
        alpha_t = alpha * target + (1.0 - alpha) * (1.0 - target)
        expected = alpha_t * modulating * bce
        focal = focal_loss_with_logits(logits, target, gamma=2.0, alpha=alpha, reduction="none")
        torch.testing.assert_close(focal, expected, rtol=1e-7, atol=1e-9)

    def test_per_class_alpha_broadcasts_over_last_dim(self):
        torch.manual_seed(3)
        logits = torch.randn(5, 4, dtype=torch.float64)
        target = torch.bernoulli(torch.full_like(logits, 0.4))
        alpha_vec = torch.tensor([0.20, 0.30, 0.40, 0.10], dtype=torch.float64)
        p = torch.sigmoid(logits)
        p_t = p * target + (1.0 - p) * (1.0 - target)
        modulating = (1.0 - p_t).pow(1.5)
        bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, target, reduction="none")
        alpha_b = alpha_vec.view(1, -1).expand_as(target)
        alpha_t = alpha_b * target + (1.0 - alpha_b) * (1.0 - target)
        expected = alpha_t * modulating * bce
        focal = focal_loss_with_logits(logits, target, gamma=1.5, alpha=alpha_vec, reduction="none")
        torch.testing.assert_close(focal, expected, rtol=1e-7, atol=1e-9)


class TestFocalReductionAndValidation:
    def test_reduction_mean_matches_per_element_then_mean(self):
        torch.manual_seed(4)
        logits = torch.randn(2, 3, dtype=torch.float64)
        target = torch.bernoulli(torch.full_like(logits, 0.5))
        per = focal_loss_with_logits(logits, target, gamma=2.0, reduction="none")
        scalar = focal_loss_with_logits(logits, target, gamma=2.0, reduction="mean")
        torch.testing.assert_close(scalar, per.mean(), rtol=1e-7, atol=1e-9)

    def test_negative_gamma_rejected(self):
        logits = torch.zeros(2, 3)
        target = torch.zeros_like(logits)
        with pytest.raises(ValueError, match=r"gamma must be >= 0"):
            focal_loss_with_logits(logits, target, gamma=-0.5)

    @pytest.mark.parametrize(
        "alpha",
        [torch.tensor([0.25, 0.25]), torch.zeros((4, 1))],
        ids=["wrong-length", "two-dimensional"],
    )
    def test_alpha_tensor_wrong_shape_rejected(self, alpha):
        logits = torch.zeros(2, 4)
        target = torch.zeros_like(logits)
        with pytest.raises(ValueError, match=r"per-class alpha must be 1-D"):
            focal_loss_with_logits(logits, target, gamma=2.0, alpha=alpha)

    def test_scalar_alpha_must_be_in_open_unit_interval(self):
        logits = torch.zeros(2, 3)
        target = torch.zeros_like(logits)
        with pytest.raises(ValueError, match=r"scalar alpha must be in \[0, 1\]"):
            focal_loss_with_logits(logits, target, gamma=2.0, alpha=1.5)
        with pytest.raises(ValueError, match=r"scalar alpha must be in \[0, 1\]"):
            focal_loss_with_logits(logits, target, gamma=2.0, alpha=-0.1)

    def test_tensor_alpha_out_of_range_rejected(self):
        logits = torch.zeros(2, 3)
        target = torch.zeros_like(logits)
        with pytest.raises(ValueError, match=r"per-class alpha entries must be in"):
            focal_loss_with_logits(logits, target, gamma=2.0, alpha=torch.tensor([0.2, 1.5, 0.4]))

    def test_tensor_alpha_non_finite_rejected(self):
        logits = torch.zeros(2, 3)
        target = torch.zeros_like(logits)
        with pytest.raises(ValueError, match=r"per-class alpha must be finite"):
            focal_loss_with_logits(
                logits, target, gamma=2.0, alpha=torch.tensor([0.2, float("nan"), 0.4])
            )


class TestFocalBfloat16Stability:
    def test_modulating_factor_finite_under_bfloat16_for_saturated_logits(self):
        logits_fp32 = torch.tensor([[8.0, -8.0, 12.0], [-12.0, 6.0, -6.0]])
        target = torch.tensor([[1.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
        with torch.amp.autocast("cpu", dtype=torch.bfloat16):
            focal = focal_loss_with_logits(logits_fp32, target, gamma=2.0, reduction="none")
        focal_fp = focal.float()
        assert torch.isfinite(focal_fp).all()
        assert (focal_fp > 0).all(), (
            f"focal loss must remain strictly positive for moderate-confidence "
            f"easy examples; got {focal_fp.tolist()}"
        )


class TestFocalGradientFiniteBelowGammaOne:
    @pytest.mark.parametrize("gamma", [0.5, 0.65, 0.9])
    def test_saturated_logits_give_finite_gradient(self, gamma):
        logits = torch.tensor([[17.0, -17.0, 40.0], [-40.0, 3.0, -3.0]], requires_grad=True)
        target = torch.tensor([[1.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
        focal_loss_with_logits(logits, target, gamma=gamma).backward()
        assert torch.isfinite(logits.grad).all(), logits.grad.tolist()
