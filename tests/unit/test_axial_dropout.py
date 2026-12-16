import pytest

from models.hier_model import LynxECGModel
from tests.unit.test_checkpoint import _save
from training.checkpoint import reconstruct_model_from_ckpt

pytestmark = [pytest.mark.unit]


def test_axial_dropout_sets_the_axial_layers_and_survives_a_checkpoint(tmp_path) -> None:
    model = LynxECGModel(
        num_classes=3,
        num_leads=2,
        hidden_channels=16,
        beat_encoder="gine",
        dropout=0.3,
        axial_dropout=0.0,
    )
    layers = [*model.axial.beat_layers, *model.axial.lead_layers]
    assert {(layer.dropout_p, layer.dropout.p) for layer in layers} == {(0.0, 0.0)}
    assert model.subgraph_encoder.dropout.p == 0.3
    rebuilt, state = reconstruct_model_from_ckpt(_save(tmp_path, model))
    assert state["model_hparams"]["axial_dropout"] == 0.0
    assert rebuilt.hparams == model.hparams
