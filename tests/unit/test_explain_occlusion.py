from __future__ import annotations

import pytest
import torch

from explain.occlusion import (
    EmptyExamError,
    EmptySubgraphError,
    delete_nodes,
    delete_nodes_with_cascade,
    delete_subgraphs,
    target_scores,
)
from tests.fixtures.hier_graph import (
    tiny_hier_model as _model,
)
from tests.fixtures.hier_graph import with_beat_timing

pytestmark = pytest.mark.unit


def _two_beat_inputs() -> dict:
    t = torch.tensor([-0.3, -0.1, 0.0, 0.15, 0.3, -0.2, 0.0, 0.25])
    y = torch.tensor([0.0, 1.0, -0.5, 0.2, 0.1, 0.3, 0.9, 0.0])
    sgnb = torch.tensor([0, 0, 0, 0, 0, 1, 1, 1])
    pairs = [(0, 1), (1, 2), (2, 3), (3, 4), (5, 6), (6, 7)]
    edge_index = torch.tensor(pairs, dtype=torch.long).T
    src, dst = edge_index
    base = with_beat_timing(
        {
            "x": torch.stack([y, torch.linspace(0, 1, 8)], dim=1),
            "edge_index": edge_index,
            "edge_attr": torch.stack([t[dst] - t[src], y[dst] - y[src]], dim=1),
            "subgraph_node_batch": sgnb,
            "subgraph_lead": torch.tensor([0, 1], dtype=torch.long),
            "subgraph_exam": torch.zeros(2, dtype=torch.long),
            "batch_size": 1,
        }
    )
    base["node_rpeak_t"] = t
    return base


def test_delete_nodes_rebuilds_dual_nvg_edges_and_rejects_empty_subgraph():
    inputs = _two_beat_inputs()
    remove = torch.zeros(8, dtype=torch.bool)
    remove[[1, 2]] = True
    out = delete_nodes(inputs, remove)

    assert out["x"].shape == (6, 2)
    assert out["node_rpeak_t"].tolist() == pytest.approx([-0.3, 0.15, 0.3, -0.2, 0.0, 0.25])
    src, dst = out["edge_index"]
    assert bool((src < dst).all())
    assert (0, 1) in set(map(tuple, out["edge_index"].T.tolist()))
    torch.testing.assert_close(
        out["edge_attr"][:, 0], out["node_rpeak_t"][dst] - out["node_rpeak_t"][src]
    )
    torch.testing.assert_close(out["edge_attr"][:, 1], out["x"][dst, 0] - out["x"][src, 0])

    with pytest.raises(EmptySubgraphError):
        delete_nodes(inputs, torch.tensor([False, False, False, False, False, True, True, True]))


def test_delete_empty_mask_preserves_exact_integer_edges_and_predictions():
    import numpy as np

    from config.train_models import SubgraphRepresentationConfig
    from dataset.nvg_int import build_dual_nvg_time_int_batch

    t_u16 = np.array([0, 3, 6, 90, 180], dtype=np.uint16)
    y_i16 = np.array([0, 1, 2, 90, 0], dtype=np.int16)
    ptr = np.array([0, 5], dtype=np.int64)
    edges_local, _ = build_dual_nvg_time_int_batch(t_u16, y_i16, ptr)
    edge_index = torch.from_numpy(edges_local.astype(np.int64))
    t = torch.from_numpy(((t_u16.astype(np.float32) - 90.0) / 300.0).astype(np.float32))
    y = torch.from_numpy((y_i16.astype(np.float32) / 256.0).astype(np.float32))
    src, dst = edge_index
    inputs = with_beat_timing(
        {
            "x": torch.stack([y, torch.from_numpy((t_u16 / 180.0).astype(np.float32))], dim=1),
            "edge_index": edge_index,
            "edge_attr": torch.stack([t[dst] - t[src], y[dst] - y[src]], dim=1),
            "subgraph_node_batch": torch.zeros(5, dtype=torch.long),
            "subgraph_lead": torch.zeros(1, dtype=torch.long),
            "subgraph_exam": torch.zeros(1, dtype=torch.long),
            "batch_size": 1,
        }
    )
    inputs["node_rpeak_t"] = t
    torch.manual_seed(0)
    model = _model().eval()
    out = delete_nodes(inputs, torch.zeros(5, dtype=torch.bool), exact_coords=(t_u16, y_i16))
    assert torch.equal(out["edge_index"], inputs["edge_index"])
    with torch.no_grad():
        torch.testing.assert_close(model(**out).logits, model(**inputs).logits)

    chain = delete_nodes(
        inputs,
        torch.zeros(5, dtype=torch.bool),
        representation=SubgraphRepresentationConfig(
            adjacency="temporal_chain", edge_attributes="zero"
        ),
    )
    assert chain["edge_index"].shape == (2, 4) and torch.equal(
        chain["edge_attr"], torch.zeros((4, 2))
    )

    scores = target_scores(model, inputs, target_classes=(0, 2))
    with torch.no_grad():
        logits = model(**inputs).logits[0]
    assert list(scores) == [0, 2]
    assert scores[0].logit == pytest.approx(float(logits[0]))
    assert scores[2].probability == pytest.approx(float(torch.sigmoid(logits[2])))
    for bad, msg in (((), "non-empty"), ((0, 0), "unique"), ((model.num_classes,), "must lie")):
        with pytest.raises(ValueError, match=msg):
            target_scores(model, inputs, target_classes=bad)


def test_delete_subgraphs_and_cascade_remove_emptied_subgraphs():
    inputs = _two_beat_inputs()
    sub = delete_subgraphs(inputs, torch.tensor([True, False]))
    assert sub["x"].shape == (3, 2)
    assert sub["subgraph_lead"].tolist() == [1]
    assert sub["subgraph_node_batch"].tolist() == [0, 0, 0]
    with pytest.raises(EmptyExamError):
        delete_subgraphs(inputs, torch.tensor([True, True]))

    remove = torch.tensor([True, False, False, False, False, True, True, True])
    res = delete_nodes_with_cascade(inputs, remove)
    assert res.removed_nodes == 4 and res.removed_subgraphs == 1
    assert res.inputs["x"].shape == (4, 2)
    assert res.inputs["subgraph_lead"].tolist() == [0]
    assert res.inputs["subgraph_node_batch"].tolist() == [0, 0, 0, 0]
