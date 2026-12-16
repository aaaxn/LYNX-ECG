from __future__ import annotations

import numpy as np
import pytest
import torch

from config.train_models import AugmentConfig
from models.hier_model import LynxECGModel
from tests.fixtures.synthetic_graph_hdf5 import build_tiny_hdf5
from training.beat_timing import BEAT_FEATURE_NAMES, beat_timing
from training.dataset import ExamGraphDataset
from training.inference import batch_to_forward_kwargs

pytestmark = pytest.mark.integration

COMBO = {
    "beat_encoder": "gine",
    "node_rpeak_time": True,
    "phase1_readout": "regional",
}


def test_beat_timing_stays_inside_each_lead() -> None:
    lead = np.array([0, 0, 0, 1, 1])
    fields = {
        "graph_r_peak_sample": np.array([50, 150, 270, 40, 140]),
        "graph_start_sample": np.array([0, 100, 210, 0, 90]),
        "graph_end_sample": np.array([99, 209, 299, 89, 299]),
        "graph_boundary_type": np.array([1, 0, 2, 1, 2], dtype=np.int8),
        "graph_rpeak_polarity": np.array([1, 1, 1, -1, -1], dtype=np.int8),
        "graph_original_num_nodes": np.array([100, 110, 90, 90, 210]),
    }
    nodes = np.array([2, 1, 1, 1, 1])
    node_t = np.array([0.0, 0.5, 0.6, 0.0, 0.1, 0.5], dtype=np.float32)
    node_rpeak_t, feat, rpeak_t = beat_timing(lead, fields, nodes, node_t, 100.0)
    col = {name: feat[:, i] for i, name in enumerate(BEAT_FEATURE_NAMES)}
    np.testing.assert_allclose(node_rpeak_t, [-0.5, 0.0, 0.1, -0.6, -0.3, 0.0], atol=1e-6)
    np.testing.assert_allclose(col["rr_prev"], [0.0, 1.0, 1.2, 0.0, 1.0], atol=1e-6)
    np.testing.assert_allclose(col["rr_next"], [1.0, 1.2, 0.0, 1.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(col["log_rr_ratio"], [0.0, np.log(1.2), 0.0, 0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(col["hr_local"], [0.6, 60 / 1.1 / 100, 0.5, 0.6, 0.6], atol=1e-6)
    np.testing.assert_allclose(rpeak_t, [0.5, 1.5, 2.7, 0.4, 1.4], atol=1e-6)


def _logits(model: LynxECGModel, ds: ExamGraphDataset, items: list[int]) -> torch.Tensor:
    with torch.no_grad():
        return model(**batch_to_forward_kwargs(ds.__getitems__(items).to("cpu"))).logits


def test_combo_logits_of_an_exam_do_not_depend_on_its_batch(tmp_path) -> None:
    path = build_tiny_hdf5(tmp_path)
    ds = ExamGraphDataset(path, exam_indices=[0, 1, 2], num_leads=2, beat_timing=True)
    dropped = ExamGraphDataset(
        path,
        exam_indices=[0, 1, 2],
        num_leads=2,
        beat_timing=True,
        augment=AugmentConfig(lead_dropout_p=1.0, lead_dropout_max=1),
    )
    torch.manual_seed(0)
    model = LynxECGModel(num_classes=6, num_leads=2, hidden_channels=16, **COMBO).eval()
    np.testing.assert_allclose(
        _logits(model, ds, [1, 0, 2])[1], _logits(model, ds, [0])[0], atol=1e-5
    )

    dropped._rng = np.random.default_rng(5)
    one_lead_alone = _logits(model, dropped, [1])
    dropped._rng = np.random.default_rng(5)
    one_lead_in_batch = _logits(model, dropped, [1, 0])
    np.testing.assert_allclose(one_lead_in_batch[0], one_lead_alone[0], atol=1e-5)
    assert not np.allclose(one_lead_alone[0], _logits(model, ds, [1])[0], atol=1e-5)

    with torch.no_grad():
        out = model(
            **batch_to_forward_kwargs(ds.__getitems__([0, 1]).to("cpu")), return_attention=True
        )
    attention = out.attention
    assert attention is not None and attention.inter_lead_per_class is not None
    assert attention.inter_lead_per_class.shape == (2, 6, 2)
    torch.testing.assert_close(attention.inter_lead.sum(dim=1), torch.ones(2))


def test_augmentation_draws_differ_between_ddp_ranks(tmp_path, monkeypatch) -> None:
    path = build_tiny_hdf5(tmp_path)
    augment = AugmentConfig(amplitude_scale=(0.5, 2.0))

    def draws(rank: int) -> np.ndarray:
        monkeypatch.setattr("training.ddp.rank", lambda: rank)
        ds = ExamGraphDataset(
            path, exam_indices=[0, 1, 2], num_leads=2, beat_timing=True, augment=augment
        )
        torch.manual_seed(0)
        return ds.__getitems__([0, 1, 2]).x[:, 0].numpy()

    assert np.array_equal(draws(0), draws(0))
    assert not np.allclose(draws(0), draws(1))


def test_amplitude_scale_keeps_the_lead_ratios_of_an_exam(tmp_path) -> None:
    path = build_tiny_hdf5(tmp_path)
    plain = ExamGraphDataset(path, exam_indices=[0, 1, 2], num_leads=2, beat_timing=True)
    ds = ExamGraphDataset(
        path,
        exam_indices=[0, 1, 2],
        num_leads=2,
        beat_timing=True,
        augment=AugmentConfig(amplitude_scale=(0.5, 2.0)),
    )
    batch = ds.__getitems__([0, 1, 2]).to("cpu")
    full = plain.__getitems__([0, 1, 2]).to("cpu")
    node_exam = batch.subgraph_exam[batch.subgraph_node_batch]
    node_lead = batch.subgraph_lead[batch.subgraph_node_batch]
    ratio = batch.x[:, 0] / full.x[:, 0]
    for e in range(3):
        r = ratio[node_exam == e]
        assert torch.unique(node_lead[node_exam == e]).numel() == 2
        torch.testing.assert_close(r, r[:1].expand_as(r))


def test_lead_dropout_and_jitter_give_a_valid_batch(tmp_path) -> None:
    path = build_tiny_hdf5(tmp_path)
    plain = ExamGraphDataset(path, exam_indices=[0, 1, 2], num_leads=2, beat_timing=True)
    augment = AugmentConfig(lead_dropout_p=1.0, lead_dropout_max=2, amplitude_scale=(0.8, 1.2))
    ds = ExamGraphDataset(
        path, exam_indices=[0, 1, 2], num_leads=2, beat_timing=True, augment=augment
    )
    batch = ds.__getitems__([0, 1, 2]).to("cpu")
    full = plain.__getitems__([0, 1, 2]).to("cpu")

    exam, lead = batch.subgraph_exam, batch.subgraph_lead
    for e in range(3):
        assert torch.unique(lead[exam == e]).numel() == 1
    src, dst = batch.super_edge_index
    assert torch.equal(exam[src], exam[dst]) and torch.equal(lead[src], lead[dst])
    assert torch.equal(
        (batch.subgraph_beat[src] - batch.subgraph_beat[dst]).abs(), torch.ones_like(src)
    )
    assert batch.beat_feat.shape[0] == lead.numel()
    assert batch.node_rpeak_t.shape[0] == batch.x.shape[0]

    kept = torch.isin(full.subgraph_exam * 2 + full.subgraph_lead, exam * 2 + lead)
    node_kept = kept[full.subgraph_node_batch]
    ratio = batch.x[:, 0] / full.x[node_kept, 0]
    assert torch.equal(batch.x[:, 1], full.x[node_kept, 1])
    assert torch.equal(batch.node_rpeak_t, full.node_rpeak_t[node_kept])
    for g in range(lead.numel()):
        r = ratio[batch.subgraph_node_batch == g]
        assert float(r.min()) >= 0.8 and float(r.max()) <= 1.2
        torch.testing.assert_close(r, r[:1].expand_as(r))
    src_n, dst_n = batch.edge_index
    torch.testing.assert_close(batch.edge_attr[:, 1], batch.x[dst_n, 0] - batch.x[src_n, 0])
