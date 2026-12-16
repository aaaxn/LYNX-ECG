from __future__ import annotations

import pytest
from pydantic import ValidationError

from config.train_models import SamplingConfig

pytestmark = pytest.mark.unit


def test_dynamic_mode_requires_negatives_per_epoch():
    with pytest.raises(ValidationError, match="n_neg"):
        SamplingConfig.model_validate({"mode": "dynamic_pos_neg"})


def test_natural_mode_rejects_negatives_per_epoch():
    with pytest.raises(ValidationError, match="n_neg"):
        SamplingConfig.model_validate({"mode": "natural", "n_neg": 1000})
