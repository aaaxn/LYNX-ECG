from __future__ import annotations

import pytest
import torch

from explain.replicate import replicate_inputs
from tests.fixtures.hier_graph import (
    single_exam_ring_inputs as _single_exam_inputs,
)
from tests.fixtures.hier_graph import (
    tiny_hier_model as _model,
)
from tests.fixtures.hier_graph import with_beat_timing

pytestmark = pytest.mark.unit


def _two_subgraph_inputs() -> dict:
    x = torch.randn(5, 2)
    edge_index = torch.tensor([[0, 1, 2, 3], [1, 2, 0, 4]], dtype=torch.long)
    edge_attr = torch.randn(4, 3)
    subgraph_node_batch = torch.tensor([0, 0, 0, 1, 1], dtype=torch.long)
    super_edge_index = torch.tensor([[0], [1]], dtype=torch.long)
    super_edge_step = torch.tensor([1], dtype=torch.long)
    subgraph_lead = torch.tensor([0, 1], dtype=torch.long)
    subgraph_exam = torch.tensor([0, 0], dtype=torch.long)
    return with_beat_timing(
        {
            "x": x,
            "edge_index": edge_index,
            "edge_attr": edge_attr,
            "subgraph_node_batch": subgraph_node_batch,
            "super_edge_index": super_edge_index,
            "super_edge_step": super_edge_step,
            "subgraph_lead": subgraph_lead,
            "subgraph_exam": subgraph_exam,
            "batch_size": 1,
        }
    )


def test_replicate_shapes_and_offsets():
    inputs = _two_subgraph_inputs()
    inputs["max_beat_nodes"] = 3
    n = 3

    rep = replicate_inputs(inputs, n)

    assert rep["x"].shape == (15, 2)
    assert rep["max_beat_nodes"] == 3
    assert rep["edge_index"].shape == (2, 12)
    copy0 = inputs["edge_index"]
    copy1 = rep["edge_index"][:, 4:8]
    assert torch.equal(copy1, copy0 + 5)
    copy2 = rep["edge_index"][:, 8:12]
    assert torch.equal(copy2, copy0 + 10)

    assert int(rep["subgraph_node_batch"].max()) == 5
    assert rep["edge_attr"].shape == (12, 3)
    assert rep["super_edge_index"].shape == (2, 3)
    assert torch.equal(rep["super_edge_step"], inputs["super_edge_step"].repeat(3))
    assert torch.equal(rep["subgraph_lead"], inputs["subgraph_lead"].repeat(3))

    assert torch.equal(rep["subgraph_exam"], torch.tensor([0, 0, 1, 1, 2, 2]))
    assert rep["batch_size"] == 3


def test_replicated_copies_are_independent():
    torch.manual_seed(0)
    model = _model()
    model.eval()
    inputs = _single_exam_inputs()
    n_nodes = inputs["x"].shape[0]

    with torch.no_grad():
        baseline_logits = model(**inputs).logits[0]

    rep = replicate_inputs(inputs, 3)
    x_rep = rep["x"].clone()
    x_rep[n_nodes : 2 * n_nodes] = 0.0
    rep["x"] = x_rep

    with torch.no_grad():
        rep_logits = model(**rep).logits

    assert torch.allclose(rep_logits[0], baseline_logits, atol=1e-5)
    assert torch.allclose(rep_logits[2], baseline_logits, atol=1e-5)
    assert not torch.allclose(rep_logits[1], baseline_logits, atol=1e-5)


def test_rejects_unknown_keys():
    inputs = _two_subgraph_inputs()
    inputs["bogus"] = torch.zeros(1)
    with pytest.raises(ValueError, match="unexpected keys"):
        replicate_inputs(inputs, 2)
