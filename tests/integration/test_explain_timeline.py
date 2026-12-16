from __future__ import annotations

import dataclasses

import h5py
import numpy as np
import pytest
import torch
from torch_geometric.data import Batch

from explain import beat_edits as edits
from explain.lead_game import (
    check_lead_factorization,
    coalition_logits,
    exact_lead_shapley,
    lead_tokens,
    subset_masks,
)
from explain.timeline import TimelineSource, to_data
from models.hier_model import LynxECGModel
from tests.fixtures.synthetic_graph_hdf5 import build_tiny_hdf5
from training.beat_timing import BEAT_FEATURE_NAMES
from training.dataset import ExamGraphDataset
from training.inference import batch_to_forward_kwargs

pytestmark = pytest.mark.integration

COMBO = {
    "beat_encoder": "gine",
    "node_rpeak_time": True,
    "phase1_readout": "regional",
}
FEATURE = {name: i for i, name in enumerate(BEAT_FEATURE_NAMES)}


@pytest.fixture
def tiny(tmp_path):
    path = build_tiny_hdf5(tmp_path)
    with h5py.File(path, "r") as h5:
        yield path, TimelineSource(h5)


def test_unedited_timeline_reproduces_every_loader_input(tiny) -> None:
    path, source = tiny
    dataset = ExamGraphDataset(path, exam_indices=[0, 1, 2], num_leads=2, beat_timing=True)
    for e in range(3):
        item, rebuilt = dataset[e], to_data(source.exam(e))
        for key, value in item:
            assert torch.equal(value, getattr(rebuilt, key)), key


def test_uniform_rate_scales_every_time_input_and_keeps_relative_position(tiny) -> None:
    _, source = tiny
    timeline = source.exam(0)
    intact, slow = to_data(timeline), to_data(edits.uniform_rate(timeline, 2.0))
    torch.testing.assert_close(slow.x, intact.x)
    torch.testing.assert_close(slow.edge_attr[:, 0], 2.0 * intact.edge_attr[:, 0])
    torch.testing.assert_close(slow.node_rpeak_t, 2.0 * intact.node_rpeak_t)
    torch.testing.assert_close(slow.beat_rpeak_t.diff(), 2.0 * intact.beat_rpeak_t.diff())
    for name in ("rr_prev", "rr_next"):
        torch.testing.assert_close(
            slow.beat_feat[:, FEATURE[name]], 2.0 * intact.beat_feat[:, FEATURE[name]]
        )


def test_segment_duration_moves_only_nodes_inside_the_beat(tiny) -> None:
    _, source = tiny
    timeline = source.exam(0)
    span = np.array([b.span for b in timeline.beats])
    r = np.array([b.r_local for b in timeline.beats])
    marks = np.stack([r - 150, r - 20, r + 30, r + 100, r + 250], axis=1)
    result = edits.segment_duration(timeline, marks, "pr", 200.0, rebuild=False)
    assert result.unchanged_fraction == 0.0
    intact, edited = to_data(timeline), to_data(result.timeline)
    torch.testing.assert_close(edited.beat_feat, intact.beat_feat)
    torch.testing.assert_close(edited.beat_rpeak_t, intact.beat_rpeak_t)
    assert torch.equal(edited.edge_index, intact.edge_index)
    moved = (edited.node_rpeak_t - intact.node_rpeak_t).abs() > 1e-6
    assert bool(moved.any())
    assert bool((intact.node_rpeak_t[moved] < -0.02 / 1.0).all())
    for beat, length in zip(result.timeline.beats, span, strict=True):
        assert beat.span == length


def test_lead_subsets_from_cached_tokens_match_deleting_the_leads(tiny) -> None:
    path, _ = tiny
    dataset = ExamGraphDataset(path, exam_indices=[0, 1, 2], num_leads=2, beat_timing=True)
    torch.manual_seed(0)
    model = LynxECGModel(num_classes=6, num_leads=2, hidden_channels=16, **COMBO).eval()
    inputs = batch_to_forward_kwargs(Batch.from_data_list([dataset[1]]))
    tokens, present, logits = lead_tokens(model, inputs)
    masks = subset_masks([0, 1], 2, tokens.device)
    full = coalition_logits(model, tokens[0], masks[-1:])
    torch.testing.assert_close(full[0], logits[0], atol=1e-5, rtol=0)
    assert check_lead_factorization(model, inputs, masks[1:]) < 1e-5
    game = exact_lead_shapley(model, tokens[0], present[0])
    assert game["efficiency_error"] < 1e-9
    assert np.isfinite(np.asarray(game["empty_logits"])).all()


def test_interpolating_nodes_keeps_the_other_nodes_and_their_samples(tiny) -> None:
    _, source = tiny
    timeline = dataclasses.replace(source.exam(0), max_gap_samples=10_000)
    sizes = [b.node_pos.size for b in timeline.beats]
    remove = np.zeros(sum(sizes), dtype=bool)
    first = timeline.beats[0]
    inner = np.arange(1, first.node_pos.size - 1)
    remove[inner[::2]] = True
    out = edits.interpolate_nodes(timeline, remove)
    assert to_data(edits.interpolate_nodes(timeline, np.zeros_like(remove))).x.equal(
        to_data(timeline).x
    )
    kept_pos = first.node_pos[~remove[: sizes[0]]]
    new = out.beats[0]
    assert np.isin(kept_pos, new.node_pos).all()
    assert new.node_pos.size < first.node_pos.size
    np.testing.assert_array_equal(
        new.amp[np.isin(new.node_pos, kept_pos)], first.amp[~remove[: sizes[0]]]
    )
    for b0, b1 in zip(timeline.beats[1:], out.beats[1:], strict=True):
        np.testing.assert_array_equal(b0.node_pos, b1.node_pos)


def test_pr_across_beats_keeps_its_own_pr_and_moves_p_across_the_cut(tiny) -> None:
    _, source = tiny
    stored = source.exam(0)
    contiguous = [
        dataclasses.replace(
            b,
            start=701.0 * b.index,
            end=701.0 * b.index + b.span,
            r_peak=701.0 * b.index + b.r_local,
        )
        for b in stored.beats
    ]
    timeline = dataclasses.replace(stored, beats=tuple(contiguous), max_gap_samples=10_000)
    marks = np.tile([250.0, 330.0, 380.0, 420.0, 600.0], (len(contiguous), 1))
    own = edits.pr_across_beats(timeline, marks, 80.0)
    for b0, b1 in zip(timeline.beats, own.timeline.beats, strict=True):
        np.testing.assert_allclose(b1.node_pos, b0.node_pos)
        np.testing.assert_array_equal(b1.edge_index, b0.edge_index)
    long = edits.pr_across_beats(timeline, marks, 400.0)
    assert long.unchanged_fraction == 0.0
    assert long.crossed_fraction == 1.0
    for b0, b1 in zip(timeline.beats, long.timeline.beats, strict=True):
        assert (b0.start, b0.end, b0.r_peak) == (b1.start, b1.end, b1.r_peak)
        assert b1.node_pos[0] == 0.0 and b1.node_pos[-1] == b1.span
    assert long.timeline.beats[0].node_pos.size > timeline.beats[0].node_pos.size
    last_before, last_after = timeline.beats[2], long.timeline.beats[2]
    pre = lambda b: int(((b.node_pos > 0) & (b.node_pos < 330.0)).sum())  # noqa: E731
    assert pre(last_after) < pre(last_before)
