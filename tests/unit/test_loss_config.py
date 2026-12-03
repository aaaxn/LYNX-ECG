from __future__ import annotations

import pytest
from pydantic import ValidationError

from config.train_models import LossConfig, TrainPreset

pytestmark = pytest.mark.unit


def _minimal_train_dict(**overrides) -> dict:
    base: dict = {
        "run_name": "test_run",
        "dataset_path": "graph_datasets/ptbxl/some.h5",
        "test_dataset_path": "graph_datasets/codetest/test.h5",
        "split": "split_paper",
        "split_paths": {"split_paper": "splits/test.csv"},
    }
    base.update(overrides)
    return base


class TestLossConfigDefaults:
    def test_no_loss_block_defaults_to_bce_none(self):
        preset = TrainPreset.model_validate(_minimal_train_dict())
        assert preset.loss.type == "bce"
        assert preset.loss.pos_weight == "none"


class TestLossConfigRejections:
    def test_explicit_list_with_non_positive_rejected(self):
        with pytest.raises(ValidationError, match=r"strictly positive"):
            LossConfig.model_validate({"type": "bce", "pos_weight": [1.0, 0.0, 1.0]})

    def test_explicit_empty_list_rejected(self):
        with pytest.raises(ValidationError, match=r"non-empty"):
            LossConfig.model_validate({"type": "bce", "pos_weight": []})

    @pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
    def test_explicit_list_non_finite_rejected(self, bad):
        with pytest.raises(ValidationError, match=r"finite"):
            LossConfig.model_validate({"type": "bce", "pos_weight": [1.0, bad, 1.0]})


class TestLossConfigFocalType:
    def test_focal_requires_gamma(self):
        with pytest.raises(ValidationError, match=r"type='focal' requires gamma"):
            LossConfig.model_validate({"type": "focal"})

    def test_focal_rejects_negative_gamma(self):
        with pytest.raises(ValidationError, match=r"gamma must be >= 0"):
            LossConfig.model_validate({"type": "focal", "gamma": -0.1})

    def test_focal_rejects_scalar_alpha_outside_unit_interval(self):
        with pytest.raises(ValidationError, match=r"scalar alpha must be in"):
            LossConfig.model_validate({"type": "focal", "gamma": 2.0, "alpha": 1.5})

    def test_focal_rejects_pos_weight(self):
        with pytest.raises(ValidationError, match=r"type='focal'.*pos_weight"):
            LossConfig.model_validate({"type": "focal", "gamma": 2.0, "pos_weight": "inv_freq"})

    def test_bce_rejects_gamma(self):
        with pytest.raises(ValidationError, match=r"type='bce'.*gamma"):
            LossConfig.model_validate({"type": "bce", "gamma": 2.0})

    def test_bce_rejects_alpha(self):
        with pytest.raises(ValidationError, match=r"type='bce'.*alpha"):
            LossConfig.model_validate({"type": "bce", "alpha": 0.25})

    def test_focal_alpha_list_non_finite_rejected(self):
        with pytest.raises(ValidationError, match=r"finite"):
            LossConfig.model_validate(
                {"type": "focal", "gamma": 2.0, "alpha": [0.25, float("nan"), 0.25]}
            )

    def test_focal_alpha_list_out_of_range_rejected(self):
        with pytest.raises(ValidationError, match=r"alpha list entries"):
            LossConfig.model_validate({"type": "focal", "gamma": 2.0, "alpha": [0.25, 1.5, 0.25]})
