from __future__ import annotations

import pytest
from pydantic import ValidationError

from config.train_models import SamplingConfig, TrainPreset

pytestmark = pytest.mark.unit


def test_presets_default_to_natural_sampling():
    preset = TrainPreset.model_validate(
        {
            "run_name": "r",
            "dataset_path": "graph_datasets/ptbxl/some.h5",
            "test_dataset_path": "graph_datasets/codetest/test.h5",
            "split": "split_paper",
            "split_paths": {"split_paper": "splits/some.csv"},
        }
    )

    assert preset.sampling == SamplingConfig(mode="natural", n_neg=None)


def test_dynamic_mode_requires_negatives_per_epoch():
    with pytest.raises(ValidationError, match="n_neg"):
        SamplingConfig.model_validate({"mode": "dynamic_pos_neg"})


def test_natural_mode_rejects_negatives_per_epoch():
    with pytest.raises(ValidationError, match="n_neg"):
        SamplingConfig.model_validate({"mode": "natural", "n_neg": 1000})
