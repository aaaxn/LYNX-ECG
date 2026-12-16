from __future__ import annotations

import numpy as np
import pytest

from config.models import DatasetConfig
from dataset.builder import process_exam
from dataset.edge_attrs import compute_edge_attrs
from dataset.loaders import ExamSample
from dataset.records import ExamResult
from tests.fixtures.synthetic_graph_hdf5 import GraphRecord, unpack_graphs

pytestmark = pytest.mark.integration


def _all_graphs(res: ExamResult) -> list[GraphRecord]:
    if res.packed is None:
        return []
    return unpack_graphs(res.packed, exam_id=res.exam_id)


def _graphs_by_lead(res: ExamResult) -> dict[int, list[GraphRecord]]:
    by_lead: dict[int, list[GraphRecord]] = {ld.lead: [] for ld in res.leads}
    for g in _all_graphs(res):
        by_lead[g.lead].append(g)
    return by_lead


def _cfg(*, graph_leads: list[int], **overrides) -> DatasetConfig:
    return DatasetConfig.model_validate(
        {
            "dataset_source": "code15",
            "source_variant": "filtered_400hz",
            "sampling_rate": 400,
            "graph_leads": graph_leads,
            "node_reduction": {"method": "uniform", "uniform": {"target_nodes": 30}},
            **overrides,
        }
    )


def _exam(exam_id: str, signal: np.ndarray, *, n_leads: int, patient_id: str = "p") -> ExamSample:
    return ExamSample(
        exam_id=exam_id,
        patient_id=patient_id,
        strat_fold=1,
        labels=np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8),
        label_names=("1dAVb", "RBBB", "LBBB", "SB", "AF", "ST"),
        label_taxonomy="code15_6class",
        signal=np.stack([signal] * n_leads, axis=0).astype(np.float32),
        sampling_rate=400,
    )


def test_process_exam_synthetic_clean(synthetic_ecg_clean):
    cfg = _cfg(graph_leads=[0, 1, 2])
    exam = _exam("e0", synthetic_ecg_clean, n_leads=3, patient_id="p_e0")
    res = process_exam(exam, cfg)
    assert isinstance(res, ExamResult)
    assert res.success
    assert res.metadata is not None
    assert len(res.leads) == 3
    assert all(ld.valid for ld in res.leads)
    by_lead = _graphs_by_lead(res)
    for ld in res.leads:
        assert ld.n_graphs >= 3
        assert len(by_lead[ld.lead]) == ld.n_graphs
        for g in by_lead[ld.lead]:
            assert isinstance(g, GraphRecord)
            assert g.node_x.shape[0] == 30
            assert g.edge_index.dtype == np.int64
            assert bool(np.all(g.edge_index[0] < g.edge_index[1]))
            assert int(g.start_sample) in g.node_original_sample.tolist()
            assert int(g.end_sample) in g.node_original_sample.tolist()


def test_process_exam_flat_signal_no_valid_leads(synthetic_ecg_flat):
    cfg = _cfg(graph_leads=[0, 1, 2])
    exam = _exam("flat", synthetic_ecg_flat, n_leads=3)
    res = process_exam(exam, cfg)
    assert not res.success
    all_skips = res.all_skips()
    assert any(s.level == "exam" and s.reason == "exam_no_valid_leads" for s in all_skips)
    assert sum(1 for s in all_skips if s.level == "lead") == 3


def test_process_exam_amplitude_norm_zero_scale_skip(synthetic_ecg_flat):
    cfg = _cfg(graph_leads=[0, 1, 2], amplitude_normalization={"method": "p95_lead_median"})
    exam = _exam("flat", synthetic_ecg_flat, n_leads=3)
    res = process_exam(exam, cfg)
    assert not res.success
    skips = res.all_skips()
    assert [s.reason for s in skips] == ["amplitude_norm_zero_scale"]
    assert skips[0].level == "exam"
    assert res.leads == []


def test_process_exam_normalization_is_gain_invariant(synthetic_ecg_clean):
    cfg = _cfg(graph_leads=[0, 1, 2], amplitude_normalization={"method": "p95_lead_median"})

    def _amplitudes(gain: float) -> np.ndarray:
        exam = _exam("g", synthetic_ecg_clean * gain, n_leads=3)
        res = process_exam(exam, cfg)
        assert res.success
        return np.concatenate([g.node_x[:, 0] for g in _all_graphs(res)])

    np.testing.assert_allclose(_amplitudes(1.0), _amplitudes(9.7), rtol=1e-4, atol=1e-4)


def test_process_exam_lead_index_out_of_range(synthetic_ecg_clean):
    cfg = _cfg(graph_leads=[0, 99])
    exam = _exam("oob", synthetic_ecg_clean, n_leads=3)
    res = process_exam(exam, cfg)
    assert res.success
    leads = {ld.lead: ld for ld in res.leads}
    assert leads[0].valid
    assert not leads[99].valid
    assert any(s.reason == "lead_index_out_of_bounds" for s in leads[99].skips)
    assert all(s.reason != "rpeak_no_valid_polarity" for s in leads[99].skips)


def test_process_exam_inverted_signal_uses_polarity_aware(
    synthetic_ecg_clean, synthetic_ecg_inverted
):
    cfg = _cfg(graph_leads=[0, 1])

    def _polarities(signal: np.ndarray) -> list[int]:
        exam = _exam("inv", signal, n_leads=2)
        res = process_exam(exam, cfg)
        assert res.success
        return [int(g.rpeak_polarity) for g in _all_graphs(res)]

    clean = _polarities(synthetic_ecg_clean)
    inverted = _polarities(synthetic_ecg_inverted)
    assert clean and len(inverted) == len(clean)
    assert inverted == [-p for p in clean]


def test_process_exam_records_have_consistent_t_and_sample(synthetic_ecg_clean):
    cfg = _cfg(graph_leads=[0])
    exam = _exam("cf", synthetic_ecg_clean, n_leads=1)
    res = process_exam(exam, cfg)
    assert res.success
    for g in _all_graphs(res):
        expected = (g.node_original_sample - g.start_sample).astype(np.float64) / 400.0
        np.testing.assert_allclose(g.node_t.astype(np.float64), expected, atol=1e-5)
        assert float(g.node_t[0]) == 0.0
        assert int(g.edge_index.max()) < g.reduced_num_nodes
        if g.edge_index.shape[1] > 0:
            derived = compute_edge_attrs(g.edge_index, g.node_t, g.node_x, ["delta_t", "delta_y"])
            assert bool(np.all(derived[:, 0] > 0))


def test_skip_events_have_exam_lead_beat(synthetic_ecg_flat):
    cfg = _cfg(graph_leads=[0, 1])
    exam = _exam("evflat", synthetic_ecg_flat, n_leads=2)
    res = process_exam(exam, cfg)
    assert not res.success
    lead_skips = [s for s in res.all_skips() if s.level == "lead"]
    assert {(s.exam_id, s.lead) for s in lead_skips} == {("evflat", 0), ("evflat", 1)}


def test_process_exam_turning_points(synthetic_ecg_clean):
    cfg = _cfg(
        graph_leads=[0, 1],
        node_reduction={
            "method": "turning_points",
            "turning_points": {"cutoff_hz": 40.0, "amplitude_source": "original"},
        },
    )
    exam = _exam("tp0", synthetic_ecg_clean, n_leads=2)
    res = process_exam(exam, cfg)
    assert isinstance(res, ExamResult)
    assert res.success
    by_lead = _graphs_by_lead(res)
    for ld in res.leads:
        assert ld.valid
        assert ld.n_graphs >= 3
        for g in by_lead[ld.lead]:
            assert isinstance(g, GraphRecord)
            assert g.node_x.shape[0] >= 2
            assert g.edge_index.dtype == np.int64
            if g.edge_index.shape[1] > 0:
                assert bool(np.all(g.edge_index[0] < g.edge_index[1]))
            assert int(g.r_peak_sample) in g.node_original_sample.tolist()


def test_process_exam_turning_points_short_lead_skips_cleanly():
    cfg = _cfg(
        graph_leads=[0],
        node_reduction={"method": "turning_points", "turning_points": {"cutoff_hz": 40.0}},
    )

    res15 = process_exam(_exam("tp15", np.zeros(15, dtype=np.float32), n_leads=1), cfg)
    reasons15 = {s.reason for s in res15.all_skips()}
    assert "signal_too_short_for_filter" in reasons15
    assert "exam_unexpected_error" not in reasons15

    res16 = process_exam(_exam("tp16", np.zeros(16, dtype=np.float32), n_leads=1), cfg)
    reasons16 = {s.reason for s in res16.all_skips()}
    assert "signal_too_short_for_filter" not in reasons16
    assert "exam_unexpected_error" not in reasons16
