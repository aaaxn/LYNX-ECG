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
from models.hier_model import LynxECGModel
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


def _timeline_inputs(r_peaks=(300, 700, 1150, 1500, 1950), leads=(0, 1)):
    import numpy as np
    from torch_geometric.data import Batch

    from dataset.beats import BoundaryType
    from explain.timeline import Beat, ExamTimeline, to_data
    from training.inference import batch_to_forward_kwargs

    rng = np.random.default_rng(3)
    beats = []
    for lead in leads:
        for k, r in enumerate(r_peaks):
            start, end = r - 150, r + 149
            pos = np.unique(np.r_[0, np.sort(rng.choice(np.arange(1, 299), 10, False)), 150, 299])
            boundary = (
                BoundaryType.FIRST
                if k == 0
                else BoundaryType.LAST
                if k == len(r_peaks) - 1
                else BoundaryType.MIDDLE
            )
            beats.append(
                Beat(
                    lead=lead,
                    index=k,
                    start=float(start),
                    end=float(end),
                    r_peak=float(r),
                    boundary=boundary,
                    polarity=1,
                    node_pos=pos.astype(np.float64),
                    amp=rng.standard_normal(pos.size).astype(np.float32),
                    edge_index=np.stack([np.arange(pos.size - 1), np.arange(1, pos.size)]),
                )
            )
    timeline = ExamTimeline(
        beats=tuple(beats),
        fs=500.0,
        node_features=("amplitude", "t_norm_beat", "dt_consecutive"),
        edge_attr_names=("delta_t", "delta_y"),
        labels=np.zeros(5, dtype=np.uint8),
    )

    def kwargs(tl):
        return batch_to_forward_kwargs(Batch.from_data_list([to_data(tl)]))

    return timeline, kwargs


def test_delete_subgraphs_refreshes_neighbor_rr_like_a_recording_without_those_beats():
    from dataclasses import replace

    from dataset.beats import BoundaryType

    timeline, kwargs = _timeline_inputs()
    inputs = kwargs(timeline)
    n = 5
    torch.manual_seed(0)
    for dropped, relabel in ((2, {}), (0, {1: BoundaryType.FIRST}), (4, {3: BoundaryType.LAST})):
        remove = torch.zeros(2 * n, dtype=torch.bool)
        remove[dropped] = True
        out = delete_subgraphs(inputs, remove)
        survivors = [
            replace(b, boundary=relabel.get(b.index, b.boundary)) if b.lead == 0 else b
            for i, b in enumerate(timeline.beats)
            if i != dropped
        ]
        expected = kwargs(timeline.with_beats(survivors))
        torch.testing.assert_close(out["beat_feat"], expected["beat_feat"], rtol=1e-5, atol=1e-6)
        assert torch.equal(out["beat_feat"][n - 1 :], inputs["beat_feat"][n:])
        stale = inputs["beat_feat"][[i for i in range(2 * n) if i != dropped]]
        assert not torch.equal(out["beat_feat"], stale)

        model = LynxECGModel(
            num_classes=5, num_leads=2, in_channels=3, hidden_channels=16,
            beat_encoder_layers=1, beat_encoder_mlp_hidden=32, beat_encoder_heads=2,
            axial_heads=2,
        ).eval()  # fmt: skip
        with torch.no_grad():
            torch.testing.assert_close(
                model(**out).logits, model(**expected).logits, rtol=1e-4, atol=1e-5
            )


def test_whole_lead_deletion_keeps_surviving_beat_features_identical():
    timeline, kwargs = _timeline_inputs()
    inputs = kwargs(timeline)
    out = delete_subgraphs(inputs, inputs["subgraph_lead"] == 0)
    assert torch.equal(out["beat_feat"], inputs["beat_feat"][5:])
    assert torch.equal(out["beat_rpeak_t"], inputs["beat_rpeak_t"][5:])


def test_cascade_refreshes_neighbors_of_an_emptied_beat():
    timeline, kwargs = _timeline_inputs()
    inputs = kwargs(timeline)
    remove = inputs["subgraph_node_batch"] == 2
    res = delete_nodes_with_cascade(inputs, remove, node_feature_names=timeline.node_features)
    assert res.removed_subgraphs == 1
    expected = kwargs(timeline.with_beats([b for i, b in enumerate(timeline.beats) if i != 2]))
    torch.testing.assert_close(res.inputs["beat_feat"], expected["beat_feat"], rtol=1e-5, atol=1e-6)


def test_rebuild_visibility_false_keeps_induced_stored_edges():
    inputs = _two_beat_inputs()
    remove = torch.zeros(8, dtype=torch.bool)
    remove[1] = True
    rebuilt = delete_nodes(inputs, remove)
    induced = delete_nodes(inputs, remove, rebuild_visibility=False)

    rebuilt_edges = set(map(tuple, rebuilt["edge_index"].T.tolist()))
    induced_edges = set(map(tuple, induced["edge_index"].T.tolist()))
    assert induced_edges == {(1, 2), (2, 3), (4, 5), (5, 6)}
    assert (0, 1) in rebuilt_edges and induced_edges < rebuilt_edges
    keep = ~remove
    old_id = keep.nonzero().flatten()
    src, dst = induced["edge_index"]
    torch.testing.assert_close(
        induced["edge_attr"][:, 0],
        inputs["node_rpeak_t"][old_id[dst]] - inputs["node_rpeak_t"][old_id[src]],
    )
    torch.testing.assert_close(induced["x"], rebuilt["x"])

    res = delete_nodes_with_cascade(inputs, remove, rebuild_visibility=False)
    assert torch.equal(res.inputs["edge_index"], induced["edge_index"])


def test_dt_consecutive_is_refreshed_with_and_without_visibility_rebuild():
    inputs = _two_beat_inputs()
    inputs["x"] = torch.stack([inputs["x"][:, 0], torch.zeros(8)], dim=1)
    remove = torch.zeros(8, dtype=torch.bool)
    remove[1] = True
    names = ("amplitude", "dt_consecutive")
    for rebuild in (True, False):
        out = delete_nodes(inputs, remove, node_feature_names=names, rebuild_visibility=rebuild)
        t = out["node_rpeak_t"]
        expected = torch.tensor(
            [t[1] - t[0], t[2] - t[1], t[3] - t[2], 0.0, t[5] - t[4], t[6] - t[5], 0.0]
        )
        torch.testing.assert_close(out["x"][:, 1], expected)


def test_empty_readout_window_fraction_counts_beats_without_window_nodes():
    from explain.occlusion import READOUT_WINDOW_KEYS, empty_readout_window_fraction

    t = torch.tensor([-0.3, 0.0, 0.2, -0.1, 0.0, 0.0, 0.0])
    batch = torch.tensor([0, 0, 0, 1, 1, 2, 2])
    out = empty_readout_window_fraction(t, batch, 4)
    assert (
        tuple(out)
        == READOUT_WINDOW_KEYS
        == (
            "[-0.55,-0.22)",
            "[-0.22,-0.06)",
            "[-0.06,0.12)",
            "[0.12,0.45)",
        )
    )
    assert out == pytest.approx({
        "[-0.55,-0.22)": 3 / 4,
        "[-0.22,-0.06)": 3 / 4,
        "[-0.06,0.12)": 1 / 4,
        "[0.12,0.45)": 3 / 4,
    })  # fmt: skip
    with pytest.raises(ValueError):
        empty_readout_window_fraction(t, batch[:-1], 3)


def test_random_matched_node_mask_matches_per_beat_counts():
    import numpy as np

    from explain.occlusion import random_matched_node_mask

    batch = torch.repeat_interleave(torch.arange(5), torch.tensor([6, 3, 8, 1, 4]))
    ref = torch.zeros(batch.numel(), dtype=torch.bool)
    ref[[0, 1, 2, 6, 7, 8, 9, 10, 11, 12, 13, 17]] = True
    a = random_matched_node_mask(ref, batch, np.random.default_rng(0))
    b = random_matched_node_mask(ref, batch, np.random.default_rng(0))
    assert a.dtype == torch.bool and a.shape == ref.shape
    assert torch.equal(a, b)
    assert torch.equal(
        torch.bincount(batch[a], minlength=5), torch.bincount(batch[ref], minlength=5)
    )
    draws = {
        tuple(random_matched_node_mask(ref, batch, np.random.default_rng(s)).tolist())
        for s in range(20)
    }
    assert len(draws) > 1
    with pytest.raises(ValueError):
        random_matched_node_mask(ref.long(), batch, np.random.default_rng(0))  # ty: ignore[invalid-argument-type]
