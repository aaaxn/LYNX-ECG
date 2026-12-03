"""Unit tests for :func:`training.loss_builder.build_train_criterion`.

This dispatcher is the single boundary that translates the declarative
``preset.loss`` into the runtime callable used by ``training.train.train``.
Coverage matters because a silent regression here (e.g. focal config
falling back to unweighted BCE) would never be caught by the existing
``LossConfig`` schema tests.

Every branch of the dispatcher is exercised against tiny synthetic inputs
on CPU; no HDF5 / DDP touch.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch import nn

from config.train_models import LossConfig
from training.loss_builder import build_train_criterion

pytestmark = pytest.mark.unit


def _train_counts() -> tuple[np.ndarray, int]:
    return np.array([5347, 8996, 5681, 5191, 7093, 6464], dtype=np.int64), 305194


class TestBuildBceCriterion:
    def test_bce_with_pos_weight_none_returns_plain_bce(self):
        counts, total = _train_counts()
        criterion = build_train_criterion(
            loss_cfg=LossConfig(),
            train_pos_counts=counts,
            train_total=total,
            device=torch.device("cpu"),
        )
        assert isinstance(criterion, nn.BCEWithLogitsLoss)
        assert criterion.pos_weight is None

    def test_bce_with_sqrt_inv_freq_returns_weighted_bce(self):
        counts, total = _train_counts()
        criterion = build_train_criterion(
            loss_cfg=LossConfig.model_validate({"type": "bce", "pos_weight": "sqrt_inv_freq"}),
            train_pos_counts=counts,
            train_total=total,
            device=torch.device("cpu"),
        )
        assert isinstance(criterion, nn.BCEWithLogitsLoss)
        assert criterion.pos_weight is not None
        expected = np.sqrt(((total - counts) / counts).astype(np.float64))
        np.testing.assert_allclose(
            criterion.pos_weight.cpu().numpy(),
            expected,
            rtol=1e-5,
            atol=1e-6,
        )

    def test_bce_with_explicit_list_returns_that_list(self):
        counts, total = _train_counts()
        weights = [3.5, 2.0, 3.5, 4.0, 2.5, 3.0]
        criterion = build_train_criterion(
            loss_cfg=LossConfig.model_validate({"type": "bce", "pos_weight": weights}),
            train_pos_counts=counts,
            train_total=total,
            device=torch.device("cpu"),
        )
        assert isinstance(criterion, nn.BCEWithLogitsLoss)
        np.testing.assert_array_equal(criterion.pos_weight.cpu().numpy(), weights)


class TestBuildFocalCriterion:
    @pytest.mark.parametrize(
        ("gamma", "alpha"),
        [(2.0, None), (1.5, 0.25), (2.0, [0.20, 0.10, 0.30, 0.20, 0.10, 0.20])],
        ids=["no-alpha", "scalar-alpha", "per-class-alpha"],
    )
    def test_focal_config_produces_mean_focal_loss(self, gamma, alpha):
        """The criterion is the Lin et al. focal loss with the configured gamma
        and alpha, mean-reduced, never a silent fallback to BCE."""
        counts, total = _train_counts()
        criterion = build_train_criterion(
            loss_cfg=LossConfig.model_validate({"type": "focal", "gamma": gamma, "alpha": alpha}),
            train_pos_counts=counts,
            train_total=total,
            device=torch.device("cpu"),
        )
        torch.manual_seed(0)
        logits = torch.randn(4, 6) * 2
        target = torch.bernoulli(torch.full_like(logits, 0.5))

        p = torch.sigmoid(logits)
        p_t = p * target + (1.0 - p) * (1.0 - target)
        a = 1.0 if alpha is None else torch.as_tensor(alpha, dtype=torch.float32)
        alpha_t = 1.0 if alpha is None else a * target + (1.0 - a) * (1.0 - target)
        expected = (alpha_t * (1.0 - p_t).pow(gamma) * -torch.log(p_t)).mean()

        torch.testing.assert_close(criterion(logits, target), expected, rtol=1e-4, atol=1e-6)

    def test_focal_per_class_alpha_length_mismatch_raises(self):
        counts, total = _train_counts()
        criterion_cfg = LossConfig.model_validate(
            {"type": "focal", "gamma": 2.0, "alpha": [0.25, 0.25, 0.25]}
        )
        with pytest.raises(ValueError, match=r"alpha list length"):
            build_train_criterion(
                loss_cfg=criterion_cfg,
                train_pos_counts=counts,
                train_total=total,
                device=torch.device("cpu"),
            )
