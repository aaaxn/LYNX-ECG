"""Node and beat deletion: rebuilt graphs against ts2vg, beat features against a fresh exam."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from lynx_ecg.explain.occlusion import EmptyExamError, delete_nodes, delete_subgraphs
from lynx_ecg.explain.timeline import ExamTimeline, exam_inputs
from tests.unit.test_explain_timeline_edits import dual_visibility, make_timeline

pytestmark = pytest.mark.unit


def _exam() -> tuple[ExamTimeline, tuple[np.ndarray, np.ndarray]]:
    """A synthetic exam snapped to the integer coordinates the HDF5 stores."""
    timeline = make_timeline((1.0, 1.2, 1.1))
    t = np.concatenate([np.rint(b.node_pos) for b in timeline.beats]).astype(np.uint16)
    y = np.concatenate([np.rint(b.amp * 100) for b in timeline.beats]).astype(np.int16)
    return timeline, (t, y)


def test_delete_nodes_rebuilds_the_dual_visibility_graph() -> None:
    timeline, (t, y) = _exam()
    inputs = exam_inputs(timeline)
    remove = torch.from_numpy(np.random.default_rng(0).random(t.size) < 0.3)
    out, emptied = delete_nodes(inputs, remove, timeline, (t, y))
    assert emptied == 0
    keep = ~remove.numpy()
    edges = set(map(tuple, out["edge_index"].T.tolist()))
    batch, offset, expected = out["subgraph_node_batch"].numpy(), 0, set()
    for beat in range(len(timeline.beats)):
        nodes = batch == beat
        pairs = dual_visibility(t[keep][nodes].astype(float), y[keep][nodes].astype(float))
        expected |= {(a + offset, b + offset) for a, b in pairs}
        offset += int(nodes.sum())
    assert edges == expected
    src, dst = out["edge_index"]
    torch.testing.assert_close(
        out["edge_attr"][:, 0], out["node_rpeak_t"][dst] - out["node_rpeak_t"][src]
    )
    torch.testing.assert_close(out["edge_attr"][:, 1], out["x"][dst, 0] - out["x"][src, 0])
    step = out["node_rpeak_t"][1:] - out["node_rpeak_t"][:-1]
    same = batch[1:] == batch[:-1]
    torch.testing.assert_close(out["x"][:-1, 1][same], step[same])


def test_deleting_beats_matches_an_exam_recorded_without_them() -> None:
    timeline, coords = _exam()
    inputs = exam_inputs(timeline)
    remove = torch.tensor([beat.index == 1 for beat in timeline.beats])
    survivors = timeline.with_beats([b for b in timeline.beats if b.index != 1])
    expected = exam_inputs(survivors)
    out = delete_subgraphs(inputs, remove)
    for key in ("x", "node_rpeak_t", "subgraph_node_batch", "subgraph_lead", "beat_rpeak_t"):
        assert torch.equal(out[key], expected[key]), key
    torch.testing.assert_close(out["beat_feat"], expected["beat_feat"])

    lead_one = torch.tensor([beat.lead == 1 for beat in timeline.beats])
    assert torch.equal(delete_subgraphs(inputs, lead_one)["beat_feat"], inputs["beat_feat"][:4])

    mask = remove[inputs["subgraph_node_batch"]]
    cascaded, emptied = delete_nodes(inputs, mask, timeline, coords)
    assert emptied == 2
    assert torch.equal(cascaded["beat_feat"], out["beat_feat"])
    with pytest.raises(EmptyExamError):
        delete_nodes(inputs, torch.ones_like(mask), timeline, coords)
