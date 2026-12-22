"""The rebuilt model inputs and the lead game against the loader and the real model."""

from __future__ import annotations

import h5py
import pytest
import torch

from lynx_ecg.explain.lead_game import (
    attention_maps,
    check_lead_factorization,
    coalition_logits,
    lead_tokens,
    subset_masks,
)
from lynx_ecg.explain.node_time import model_inputs, node_variables
from lynx_ecg.explain.timeline import exam_inputs, load_timeline
from lynx_ecg.training.graph_file import GraphFile
from tests.fixtures.training import CHAIN, CPU, DUAL, tiny_model, whole_dataset, write_graph_file

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def file(tmp_path_factory: pytest.TempPathFactory) -> GraphFile:
    return write_graph_file(tmp_path_factory.mktemp("timeline") / "tiny.h5", n_exams=3)


@pytest.mark.parametrize("representation", [DUAL, CHAIN], ids=["visibility", "chain"])
def test_exam_inputs_and_node_variables_equal_the_loader(file, representation) -> None:
    dataset = whole_dataset(file, representation)
    with h5py.File(file.path, "r") as h5:
        for exam in range(3):
            stored = dataset.__getitems__([exam]).model_inputs(CPU)
            del stored["max_lead_beats"], stored["max_beat_nodes"]  # size hints of the loader
            timeline = load_timeline(h5, exam, representation)
            v = node_variables(timeline)
            for rebuilt in (exam_inputs(timeline), model_inputs(v, v.node_t, v.amp)):
                assert rebuilt.keys() == stored.keys()
                assert rebuilt["batch_size"] == stored["batch_size"]
                for key, value in stored.items():
                    if isinstance(value, torch.Tensor):
                        assert torch.equal(value, rebuilt[key]), key


def test_cached_lead_game_equals_the_model(file) -> None:
    model = tiny_model().eval()
    inputs = whole_dataset(file).__getitems__([1]).model_inputs(CPU)
    with torch.no_grad():
        logits = model(**inputs).logits[0]
    tokens, present = lead_tokens(model, inputs)
    masks = subset_masks([0, 1], 2, tokens.device)
    cached = coalition_logits(model, tokens, masks)
    torch.testing.assert_close(cached[-1], logits, atol=1e-5, rtol=0)
    assert present.tolist() == [True, True]
    assert check_lead_factorization(model, inputs, tokens, masks[1:]) < 1e-5

    maps = attention_maps(model, inputs)
    assert maps["inter_lead_per_class"].shape == (6, 2)
    assert maps["intra_beat"].shape == (inputs["x"].shape[0],)
    assert torch.isfinite(maps["intra_beat"]).all()
