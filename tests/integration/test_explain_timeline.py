from __future__ import annotations

from itertools import pairwise

import h5py
import numpy as np
import pytest
import torch
from torch_geometric.data import Batch

from explain.lead_game import (
    check_lead_factorization,
    coalition_logits,
    exact_lead_shapley,
    extract_attention_summary,
    lead_tokens,
    subset_masks,
)
from explain.timeline import (
    TimelineSource,
    equalize_rr,
    measured_heart_rate_bpm,
    scale_rate,
    scale_segment,
    scale_segment_fixed_hr,
    to_data,
)
from models.hier_model import LynxECGModel
from tests.fixtures.synthetic_graph_hdf5 import build_tiny_hdf5
from training.beat_timing import BEAT_FEATURE_NAMES
from training.dataset import ExamGraphDataset
from training.inference import batch_to_forward_kwargs

pytestmark = pytest.mark.integration

FEATURE = {name: i for i, name in enumerate(BEAT_FEATURE_NAMES)}


@pytest.fixture
def tiny(tmp_path):
    path = build_tiny_hdf5(tmp_path)
    with h5py.File(path, "r") as h5:
        yield path, TimelineSource(h5)


def test_unedited_timeline_reproduces_every_loader_input(tiny) -> None:
    path, source = tiny
    dataset = ExamGraphDataset(path, exam_indices=[0, 1, 2], num_leads=2)
    for e in range(3):
        item, rebuilt = dataset[e], to_data(source.exam(e))
        for key, value in item:
            assert torch.equal(value, getattr(rebuilt, key)), key


def test_scale_rate_scales_all_time_inputs_and_preserves_x(tiny) -> None:
    _, source = tiny
    timeline = source.exam(0)
    intact, slow = to_data(timeline), to_data(scale_rate(timeline, 0.5))
    torch.testing.assert_close(slow.x, intact.x)
    torch.testing.assert_close(slow.edge_attr[:, 0], 2.0 * intact.edge_attr[:, 0])
    torch.testing.assert_close(slow.node_rpeak_t, 2.0 * intact.node_rpeak_t)
    torch.testing.assert_close(slow.beat_rpeak_t.diff(), 2.0 * intact.beat_rpeak_t.diff())
    for name in ("rr_prev", "rr_next"):
        torch.testing.assert_close(
            slow.beat_feat[:, FEATURE[name]], 2.0 * intact.beat_feat[:, FEATURE[name]]
        )


def test_equalize_rr_and_scale_segment_preserve_validity(tiny) -> None:
    _, source = tiny
    timeline = source.exam(0)
    eq = to_data(equalize_rr(timeline))
    assert eq.x.shape == to_data(timeline).x.shape

    warped = to_data(scale_segment(timeline, -0.35, -0.07, 1.5))
    assert bool((warped.edge_index[0] < warped.edge_index[1]).all())
    assert bool((warped.edge_attr[:, 0] > 0).all())


def test_equalize_rr_keeps_loaded_beats_apart(tiny) -> None:
    _, source = tiny
    eq = equalize_rr(source.exam(0))
    for a, b in pairwise(eq.beats):
        if a.lead == b.lead:
            assert a.end < b.start


@pytest.mark.parametrize("segment", ["pr", "qrs", "t"])
def test_scale_segment_fixed_hr_keeps_loader_timing(tiny, segment) -> None:
    from dataset.beats import BoundaryType

    _, source = tiny
    timeline = source.exam(0)
    result = scale_segment_fixed_hr(timeline, segment, 1.4)
    interior = sum(b.boundary == BoundaryType.MIDDLE for b in timeline.beats)
    assert result.n_asked == interior and result.n_unchanged == 0
    intact, edited = to_data(timeline), to_data(result.timeline)
    assert torch.equal(edited.beat_rpeak_t, intact.beat_rpeak_t)
    assert torch.equal(edited.beat_feat, intact.beat_feat)
    assert measured_heart_rate_bpm(result.timeline) == measured_heart_rate_bpm(timeline)
    assert bool((edited.edge_index[0] < edited.edge_index[1]).all())
    assert bool((edited.edge_attr[:, 0] > 0).all())
    assert not torch.equal(edited.node_rpeak_t, intact.node_rpeak_t)


def test_lead_game_and_attention_summary_on_lynx_v3(tiny) -> None:
    path, _ = tiny
    dataset = ExamGraphDataset(path, exam_indices=[0, 1, 2], num_leads=2)
    torch.manual_seed(0)
    model = LynxECGModel(
        num_classes=5,
        num_leads=2,
        hidden_channels=16,
        beat_encoder_layers=1,
        beat_encoder_mlp_hidden=32,
        beat_encoder_heads=2,
        axial_heads=2,
    ).eval()
    inputs = batch_to_forward_kwargs(Batch.from_data_list([dataset[1]]))
    tokens, present, logits = lead_tokens(model, inputs)
    masks = subset_masks([0, 1], 2, tokens.device)
    full = coalition_logits(model, tokens[0], masks[-1:])
    torch.testing.assert_close(full[0], logits[0], atol=1e-5, rtol=0)
    assert check_lead_factorization(model, inputs, masks[1:]) < 1e-5
    game = exact_lead_shapley(model, tokens[0], present[0])
    assert game["efficiency_error"] < 1e-9
    assert np.isfinite(np.asarray(game["empty_logits"])).all()

    attn = extract_attention_summary(model, inputs)
    assert attn.inter_lead_per_class.shape == (5, 2)
    assert attn.intra_beat_node_attention.shape == (inputs["x"].shape[0],)
    assert bool(torch.isfinite(attn.intra_beat_node_attention).all())
