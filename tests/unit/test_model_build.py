from __future__ import annotations

import inspect

import pytest

from config.train_models import ModelConfig
from models.hier_model import HierGNNModel

pytestmark = [pytest.mark.unit]

_TRANSLATED_FIELDS = {"beat_encoder"}


def test_build_defaults():
    model = ModelConfig().build(num_classes=3, num_leads=2)

    assert isinstance(model, HierGNNModel)
    assert model.hparams["num_classes"] == 3
    assert model.hparams["num_leads"] == 2
    assert model.hparams["hidden_channels"] == 128


def test_build_translates_beat_encoder_subconfig_to_flat_hparams():
    config = ModelConfig.model_validate(
        {
            "hidden_channels": 16,
            "beat_encoder": {"method": "gatv2", "layers": 2, "gatv2": {"heads": 2}},
        }
    )
    model = config.build(num_classes=2, num_leads=3)

    assert model.hparams["beat_encoder"] == "gatv2"
    assert model.hparams["beat_encoder_layers"] == 2
    assert model.hparams["beat_encoder_heads"] == 2


@pytest.mark.parametrize(
    "beat_encoder",
    [
        {"method": "gcn", "layers": 2},
        {"method": "gatv2", "layers": 2, "gatv2": {"heads": 2}},
    ],
)
def test_build_leaves_inapplicable_knobs_at_model_defaults(beat_encoder):
    signature = inspect.signature(HierGNNModel.__init__)
    default_mlp_hidden = signature.parameters["beat_encoder_mlp_hidden"].default

    config = ModelConfig.model_validate({"hidden_channels": 16, "beat_encoder": beat_encoder})
    model = config.build(num_classes=2, num_leads=3)

    assert model.hparams["beat_encoder_mlp_hidden"] == default_mlp_hidden


def test_beat_encoder_rejects_subconfig_for_another_method():
    with pytest.raises(ValueError, match="does not accept"):
        ModelConfig.model_validate({"beat_encoder": {"method": "gcn", "gine": {"mlp_hidden": 32}}})


def test_beat_encoder_gatv2_heads_must_divide_hidden_channels():
    with pytest.raises(ValueError, match="divisible"):
        ModelConfig.model_validate(
            {
                "hidden_channels": 18,
                "beat_encoder": {"method": "gatv2", "gatv2": {"heads": 4}},
            }
        )
