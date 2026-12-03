"""Unit tests for :mod:`training.loss_weights`.

Covers ``compute_pos_weight``, the pure helper that turns per-class TRAIN
positive counts into a per-class ``pos_weight`` vector for
``nn.BCEWithLogitsLoss``.

Driven by the goal: every weighting recipe is derived from TRAIN counts only,
and the public interface fails loudly on impossible inputs so misconfigured
runs never silently emit garbage gradients.
"""

from __future__ import annotations

import numpy as np
import pytest

from training.loss_weights import compute_pos_weight

pytestmark = pytest.mark.unit


class TestComputePosWeightInvFreq:
    def test_inv_freq_matches_neg_over_pos_per_class(self):
        pos = [5347, 8996, 5681, 5191, 7093, 6464]
        total = 305194
        result = compute_pos_weight(pos_counts=pos, total=total, policy="inv_freq")
        assert result is not None
        assert result.shape == (6,)
        expected = np.array(
            [(total - p) / p for p in pos],
            dtype=np.float64,
        )
        np.testing.assert_allclose(result, expected, rtol=0, atol=1e-12)


class TestComputePosWeightValidation:
    def test_explicit_list_length_mismatch_rejected(self):
        with pytest.raises(ValueError, match=r"length 6"):
            compute_pos_weight(
                pos_counts=[5347, 8996, 5681, 5191, 7093, 6464],
                total=305194,
                policy=[3.5, 2.0, 3.5],
            )

    @pytest.mark.parametrize("policy", ["inv_freq", "sqrt_inv_freq"])
    def test_frequency_policies_reject_zero_positive_class(self, policy):
        with pytest.raises(ValueError, match=r"zero-positive classes=\[1\]"):
            compute_pos_weight(
                pos_counts=[5347, 0, 5681, 5191, 7093, 6464],
                total=305194,
                policy=policy,
            )

    @pytest.mark.parametrize("policy", ["inv_freq", "sqrt_inv_freq"])
    def test_frequency_policies_reject_zero_negative_class(self, policy):
        with pytest.raises(ValueError, match=r"zero-negative classes=\[1\]"):
            compute_pos_weight(
                pos_counts=[5347, 305194, 5681, 5191, 7093, 6464],
                total=305194,
                policy=policy,
            )

    def test_per_class_pos_count_exceeding_total_rejected(self):
        with pytest.raises(ValueError, match=r"per-class pos_counts"):
            compute_pos_weight(
                pos_counts=[5347, 8996, 5681, 999999, 7093, 6464],
                total=305194,
                policy="none",
            )

    def test_negative_pos_count_rejected(self):
        with pytest.raises(ValueError, match=r"non-negative"):
            compute_pos_weight(
                pos_counts=[5347, -1, 5681, 5191, 7093, 6464],
                total=305194,
                policy="none",
            )

    def test_zero_total_rejected(self):
        with pytest.raises(ValueError, match=r"total must be > 0"):
            compute_pos_weight(pos_counts=[0, 0, 0], total=0, policy="none")

    def test_pos_counts_must_be_1d(self):
        with pytest.raises(ValueError, match=r"1-D"):
            compute_pos_weight(
                pos_counts=np.zeros((2, 3), dtype=np.int64),
                total=10,
                policy="none",
            )

    def test_multilabel_sum_exceeding_total_is_accepted(self):
        result = compute_pos_weight(
            pos_counts=[3, 2, 2],
            total=4,
            policy="inv_freq",
        )
        assert result is not None
        np.testing.assert_allclose(result, [(4 - 3) / 3, (4 - 2) / 2, (4 - 2) / 2])
