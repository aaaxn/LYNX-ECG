from __future__ import annotations

import pytest
import torch

from explain.occlusion import (
    delete_nodes,
    delete_nodes_with_cascade,
    delete_subgraphs,
    target_scores,
)
from tests.fixtures.hier_graph import (
    single_exam_ring_inputs as _single_exam_inputs,
)
from tests.fixtures.hier_graph import (
    tiny_hier_model as _model,
)
from tests.fixtures.hier_graph import with_beat_timing

pytestmark = pytest.mark.unit


def _path_graph_inputs() -> dict:
    x = torch.tensor([[0.0, 0.0], [1.0, 0.1], [2.0, 0.2], [3.0, 0.3]])
    und = [(0, 1), (1, 2), (2, 3)]
    edges, edge_attrs = [], []
    for a, b in und:
        edges += [[a, b], [b, a]]
        edge_attrs += [[float(a), float(b)], [float(b), float(a)]]
    return with_beat_timing(
        {
            "x": x,
            "edge_index": torch.tensor(edges, dtype=torch.long).T,
            "edge_attr": torch.tensor(edge_attrs, dtype=torch.float32),
            "subgraph_node_batch": torch.zeros(4, dtype=torch.long),
            "super_edge_index": torch.empty((2, 0), dtype=torch.long),
            "super_edge_step": torch.empty(0, dtype=torch.long),
            "subgraph_lead": torch.zeros(1, dtype=torch.long),
            "subgraph_exam": torch.zeros(1, dtype=torch.long),
            "subgraph_beat": torch.zeros(1, dtype=torch.long),
            "batch_size": 1,
        }
    )


def test_delete_relabels_nodes_drops_incident_edges_and_bridges_the_gap():
    _model()
    inputs = _path_graph_inputs()
    remove = torch.tensor([False, True, False, False])

    out = delete_nodes(inputs, remove)

    assert torch.equal(out["x"][:, 0], torch.tensor([0.0, 2.0, 3.0]))
    assert torch.equal(out["subgraph_node_batch"], torch.zeros(3, dtype=torch.long))
    edges = {
        tuple(c): tuple(a)
        for c, a in zip(out["edge_index"].T.tolist(), out["edge_attr"].tolist(), strict=True)
    }
    assert edges == {
        (1, 2): (2.0, 3.0),
        (2, 1): (3.0, 2.0),
        (0, 1): (1.0, 3.0),
        (1, 0): (3.0, 1.0),
    }
    assert int(out["edge_index"].max()) < out["x"].shape[0]


def _forward_beats_inputs(extra_edges: list[tuple[int, int]] | None = None) -> dict:
    t = torch.tensor([0.0, 0.1, 0.25, 0.3, 0.5, 0.0, 0.2, 0.4])
    y = torch.tensor([0.0, 1.0, -0.5, 0.2, 0.1, 0.3, 0.9, 0.0])
    sgnb = torch.tensor([0, 0, 0, 0, 0, 1, 1, 1])
    pairs = [(0, 1), (1, 2), (2, 3), (3, 4), (5, 6), (6, 7), *(extra_edges or [])]
    edge_index = torch.tensor(pairs, dtype=torch.long).T
    src, dst = edge_index
    return with_beat_timing(
        {
            "x": torch.stack([y, t], dim=1),
            "edge_index": edge_index,
            "edge_attr": torch.stack([t[dst] - t[src], y[dst] - y[src]], dim=1),
            "subgraph_node_batch": sgnb,
            "super_edge_index": torch.tensor([[0, 1], [1, 0]], dtype=torch.long),
            "super_edge_step": torch.tensor([1, -1]),
            "subgraph_lead": torch.zeros(2, dtype=torch.long),
            "subgraph_exam": torch.zeros(2, dtype=torch.long),
            "subgraph_beat": torch.tensor([0, 1]),
            "batch_size": 1,
        }
    )


def test_bridge_gets_the_endpoint_differences_of_the_removed_run():
    inputs = _forward_beats_inputs()
    t, y = inputs["x"][:, 1], inputs["x"][:, 0]
    remove = torch.zeros(8, dtype=torch.bool)
    remove[[1, 2]] = True

    out = delete_nodes(inputs, remove)

    edges = {
        tuple(c): a
        for c, a in zip(out["edge_index"].T.tolist(), out["edge_attr"].tolist(), strict=True)
    }
    assert (1, 0) not in edges
    assert edges[(0, 1)] == pytest.approx([float(t[3] - t[0]), float(y[3] - y[0])])
    assert len(edges) == 3 + 1


def test_bridge_is_not_duplicated_and_runs_at_beat_ends_are_not_bridged():
    inputs = _forward_beats_inputs(extra_edges=[(0, 3)])
    remove = torch.zeros(8, dtype=torch.bool)
    remove[[1, 2]] = True
    remove[4] = True
    remove[5] = True

    out = delete_nodes(inputs, remove)

    assert sorted(map(tuple, out["edge_index"].T.tolist())) == [(0, 1), (2, 3)]


def test_bridge_requires_the_consecutive_edges_of_the_run():
    inputs = _forward_beats_inputs()
    keep_edge = ~((inputs["edge_index"][0] == 1) & (inputs["edge_index"][1] == 2))
    inputs["edge_index"] = inputs["edge_index"][:, keep_edge]
    inputs["edge_attr"] = inputs["edge_attr"][keep_edge]
    remove = torch.zeros(8, dtype=torch.bool)
    remove[[1, 2]] = True

    with pytest.raises(ValueError, match="consecutive edge"):
        delete_nodes(inputs, remove)


def test_delete_empty_mask_is_identity_for_prediction():
    torch.manual_seed(0)
    model = _model()
    model.eval()
    inputs = _single_exam_inputs()
    n = inputs["x"].shape[0]

    out = delete_nodes(inputs, torch.zeros(n, dtype=torch.bool))
    assert out["x"].shape == inputs["x"].shape
    with torch.no_grad():
        p_full = torch.sigmoid(model(**inputs).logits[0])
        p_keep = torch.sigmoid(model(**out).logits[0])
    assert torch.allclose(p_full, p_keep, atol=1e-6)


def test_target_scores_reads_multiple_classes_from_one_forward():
    torch.manual_seed(0)
    model = _model()
    model.eval()
    inputs = _single_exam_inputs()

    scores = target_scores(model, inputs, target_classes=(0, 2))
    with torch.no_grad():
        logits = model(**inputs).logits[0]

    assert list(scores) == [0, 2]
    assert scores[0].logit == pytest.approx(float(logits[0]))
    assert scores[2].probability == pytest.approx(float(torch.sigmoid(logits[2])))

    with pytest.raises(ValueError, match="non-empty and unique"):
        target_scores(model, inputs, target_classes=())
    with pytest.raises(ValueError, match="non-empty and unique"):
        target_scores(model, inputs, target_classes=(0, 0))
    with pytest.raises(ValueError, match="must lie"):
        target_scores(model, inputs, target_classes=(model.num_classes,))


def _three_subgraph_path_inputs() -> dict:
    x = torch.tensor([[0.0, 0.0], [1.0, 0.1], [2.0, 0.2], [3.0, 0.3], [4.0, 0.4], [5.0, 0.5]])
    intra_pairs = [(0, 1), (2, 3), (4, 5)]
    edges, edge_attrs = [], []
    for a, b in intra_pairs:
        edges += [[a, b], [b, a]]
        edge_attrs += [[float(a), float(b)], [float(b), float(a)]]
    return with_beat_timing(
        {
            "x": x,
            "edge_index": torch.tensor(edges, dtype=torch.long).T,
            "edge_attr": torch.tensor(edge_attrs, dtype=torch.float32),
            "subgraph_node_batch": torch.tensor([0, 0, 1, 1, 2, 2], dtype=torch.long),
            "super_edge_index": torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]], dtype=torch.long),
            "super_edge_step": torch.tensor([1, -1, 1, -1]),
            "subgraph_lead": torch.tensor([0, 0, 1], dtype=torch.long),
            "subgraph_exam": torch.tensor([0, 0, 0], dtype=torch.long),
            "subgraph_beat": torch.tensor([0, 1, 0], dtype=torch.long),
            "batch_size": 1,
        }
    )


def test_delete_subgraphs_relabels_and_drops_incident_supergraph_edges():
    _model()
    inputs = _three_subgraph_path_inputs()
    remove = torch.tensor([False, True, False])

    out = delete_subgraphs(inputs, remove)

    assert torch.equal(out["x"][:, 0], torch.tensor([0.0, 1.0, 4.0, 5.0]))
    assert torch.equal(out["subgraph_node_batch"], torch.tensor([0, 0, 1, 1]))
    assert torch.equal(out["subgraph_lead"], torch.tensor([0, 1]))
    assert torch.equal(out["subgraph_exam"], torch.tensor([0, 0]))
    assert torch.equal(out["subgraph_beat"], torch.tensor([0, 0]))
    surviving = {tuple(c) for c in out["edge_index"].T.tolist()}
    assert surviving == {(0, 1), (1, 0), (2, 3), (3, 2)}
    assert out["super_edge_index"].shape == (2, 0)
    assert out["super_edge_step"].shape == (0,)


def test_delete_nodes_with_cascade_removes_empty_subgraphs_and_partial_nodes():
    _model()
    inputs = _three_subgraph_path_inputs()
    remove = torch.tensor([False, False, True, True, True, False])

    result = delete_nodes_with_cascade(inputs, remove)
    out = result.inputs

    assert result.removed_nodes == 3
    assert result.removed_subgraphs == 1
    assert torch.equal(out["x"][:, 0], torch.tensor([0.0, 1.0, 5.0]))
    assert torch.equal(out["subgraph_node_batch"], torch.tensor([0, 0, 1]))
    assert torch.equal(out["subgraph_lead"], torch.tensor([0, 1]))
    assert torch.equal(out["subgraph_beat"], torch.tensor([0, 0]))
    assert out["super_edge_index"].shape == (2, 0)
