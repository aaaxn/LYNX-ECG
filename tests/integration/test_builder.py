from __future__ import annotations

import numpy as np
import pytest

from config.models import DatasetConfig
from dataset.builder import process_exam
from dataset.edge_attrs import compute_edge_attrs
from dataset.labels import LabelContractError
from dataset.loaders import ExamSample
from dataset.records import ExamResult, GraphRecord, unpack_graphs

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


def _cfg(**overrides) -> DatasetConfig:
    base = {
        "dataset_source": "ptbxl",
        "source_variant": "500hz",
        "sampling_rate": 500,
        "graph_leads": [0, 1, 2],
        "node_reduction": {"method": "pip_anchored", "pip_anchored": {"target_nodes": 30}},
    }
    base.update(overrides)
    return DatasetConfig.model_validate(base)


def test_process_exam_synthetic_clean(synthetic_ecg_clean):
    cfg = DatasetConfig.model_validate(
        {
            "dataset_source": "code15",
            "source_variant": "filtered_400hz",
            "sampling_rate": 400,
            "graph_leads": [0, 1, 2],
            "node_reduction": {"method": "pip_anchored", "pip_anchored": {"target_nodes": 30}},
        }
    )
    exam = ExamSample(
        exam_id="e0",
        patient_id="p_e0",
        strat_fold=1,
        labels=np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8),
        label_names=("1dAVb", "RBBB", "LBBB", "SB", "AF", "ST"),
        label_taxonomy="code15_6class",
        signal=np.stack([synthetic_ecg_clean] * 3, axis=0).astype(np.float32),
        sampling_rate=400,
    )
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


def test_process_exam_rejects_malformed_labels_before_graph_work(synthetic_ecg_clean):
    cfg = _cfg()
    exam = ExamSample(
        exam_id="bad-labels",
        patient_id="p",
        strat_fold=1,
        labels=np.array([0, 2, 0, 0, 0], dtype=np.int64),
        label_names=("NORM", "MI", "STTC", "CD", "HYP"),
        label_taxonomy="ptbxl_superclass_v1.0.3",
        signal=np.stack([synthetic_ecg_clean] * 3, axis=0).astype(np.float32),
        sampling_rate=500,
    )

    with pytest.raises(LabelContractError, match=r"exam bad-labels.*binary"):
        process_exam(exam, cfg)


def test_process_exam_flat_signal_no_valid_leads(synthetic_ecg_flat):
    cfg = DatasetConfig.model_validate(
        {
            "dataset_source": "code15",
            "source_variant": "filtered_400hz",
            "sampling_rate": 400,
            "graph_leads": [0, 1, 2],
            "node_reduction": {"method": "pip_anchored", "pip_anchored": {"target_nodes": 30}},
        }
    )
    exam = ExamSample(
        exam_id="flat",
        patient_id="p",
        strat_fold=1,
        labels=np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8),
        label_names=("1dAVb", "RBBB", "LBBB", "SB", "AF", "ST"),
        label_taxonomy="code15_6class",
        signal=np.stack([synthetic_ecg_flat] * 3, axis=0).astype(np.float32),
        sampling_rate=400,
    )
    res = process_exam(exam, cfg)
    assert not res.success
    all_skips = res.all_skips()
    assert any(s.level == "exam" and s.reason == "exam_no_valid_leads" for s in all_skips)
    assert sum(1 for s in all_skips if s.level == "lead") == 3


def test_process_exam_amplitude_norm_zero_scale_skip(synthetic_ecg_flat):
    cfg = DatasetConfig.model_validate(
        {
            "dataset_source": "code15",
            "source_variant": "filtered_400hz",
            "sampling_rate": 400,
            "graph_leads": [0, 1, 2],
            "node_reduction": {"method": "pip_anchored", "pip_anchored": {"target_nodes": 30}},
            "amplitude_normalization": {"method": "p95_lead_median"},
        }
    )
    exam = ExamSample(
        exam_id="flat",
        patient_id="p",
        strat_fold=1,
        labels=np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8),
        label_names=("1dAVb", "RBBB", "LBBB", "SB", "AF", "ST"),
        label_taxonomy="code15_6class",
        signal=np.stack([synthetic_ecg_flat] * 3, axis=0).astype(np.float32),
        sampling_rate=400,
    )
    res = process_exam(exam, cfg)
    assert not res.success
    skips = res.all_skips()
    assert [s.reason for s in skips] == ["amplitude_norm_zero_scale"]
    assert skips[0].level == "exam"
    assert res.leads == []


def test_process_exam_normalization_is_gain_invariant(synthetic_ecg_clean):
    """The same exam at two gains, with normalization on, yields identical node
    amplitudes (column 0), the whole point of the feature."""
    cfg = DatasetConfig.model_validate(
        {
            "dataset_source": "code15",
            "source_variant": "filtered_400hz",
            "sampling_rate": 400,
            "graph_leads": [0, 1, 2],
            "node_reduction": {"method": "uniform", "uniform": {"target_nodes": 30}},
            "amplitude_normalization": {"method": "p95_lead_median"},
        }
    )

    def _amplitudes(gain: float) -> np.ndarray:
        exam = ExamSample(
            exam_id="g",
            patient_id="p",
            strat_fold=1,
            labels=np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8),
            label_names=("1dAVb", "RBBB", "LBBB", "SB", "AF", "ST"),
            label_taxonomy="code15_6class",
            signal=(np.stack([synthetic_ecg_clean] * 3, axis=0) * gain).astype(np.float32),
            sampling_rate=400,
        )
        res = process_exam(exam, cfg)
        assert res.success
        return np.concatenate([g.node_x[:, 0] for g in _all_graphs(res)])

    np.testing.assert_allclose(_amplitudes(1.0), _amplitudes(9.7), rtol=1e-4, atol=1e-4)


def test_process_exam_lead_index_out_of_range(synthetic_ecg_clean):
    cfg = DatasetConfig.model_validate(
        {
            "dataset_source": "code15",
            "source_variant": "filtered_400hz",
            "sampling_rate": 400,
            "graph_leads": [0, 99],
            "node_reduction": {"method": "pip_anchored", "pip_anchored": {"target_nodes": 30}},
        }
    )
    exam = ExamSample(
        exam_id="oob",
        patient_id="p",
        strat_fold=1,
        labels=np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8),
        label_names=("1dAVb", "RBBB", "LBBB", "SB", "AF", "ST"),
        label_taxonomy="code15_6class",
        signal=np.stack([synthetic_ecg_clean] * 3, axis=0).astype(np.float32),
        sampling_rate=400,
    )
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
    """polarity_mode='auto' builds an inverted exam and flips every beat's polarity."""
    cfg = DatasetConfig.model_validate(
        {
            "dataset_source": "code15",
            "source_variant": "filtered_400hz",
            "sampling_rate": 400,
            "graph_leads": [0, 1],
            "node_reduction": {"method": "pip_anchored", "pip_anchored": {"target_nodes": 30}},
        }
    )

    def _polarities(signal: np.ndarray) -> list[int]:
        exam = ExamSample(
            exam_id="inv",
            patient_id="p",
            strat_fold=1,
            labels=np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8),
            label_names=("1dAVb", "RBBB", "LBBB", "SB", "AF", "ST"),
            label_taxonomy="code15_6class",
            signal=np.stack([signal] * 2, axis=0).astype(np.float32),
            sampling_rate=400,
        )
        res = process_exam(exam, cfg)
        assert res.success
        return [int(g.rpeak_polarity) for g in _all_graphs(res)]

    clean = _polarities(synthetic_ecg_clean)
    inverted = _polarities(synthetic_ecg_inverted)
    assert clean and len(inverted) == len(clean)
    assert inverted == [-p for p in clean]


def test_process_exam_records_have_consistent_t_and_sample(synthetic_ecg_clean):
    cfg = DatasetConfig.model_validate(
        {
            "dataset_source": "code15",
            "source_variant": "filtered_400hz",
            "sampling_rate": 400,
            "graph_leads": [0],
            "node_reduction": {"method": "pip_anchored", "pip_anchored": {"target_nodes": 30}},
        }
    )
    exam = ExamSample(
        exam_id="cf",
        patient_id="p",
        strat_fold=1,
        labels=np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8),
        label_names=("1dAVb", "RBBB", "LBBB", "SB", "AF", "ST"),
        label_taxonomy="code15_6class",
        signal=np.stack([synthetic_ecg_clean], axis=0).astype(np.float32),
        sampling_rate=400,
    )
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
    cfg = DatasetConfig.model_validate(
        {
            "dataset_source": "code15",
            "source_variant": "filtered_400hz",
            "sampling_rate": 400,
            "graph_leads": [0, 1],
            "node_reduction": {"method": "pip_anchored", "pip_anchored": {"target_nodes": 30}},
        }
    )
    exam = ExamSample(
        exam_id="evflat",
        patient_id="p",
        strat_fold=1,
        labels=np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8),
        label_names=("1dAVb", "RBBB", "LBBB", "SB", "AF", "ST"),
        label_taxonomy="code15_6class",
        signal=np.stack([synthetic_ecg_flat] * 2, axis=0).astype(np.float32),
        sampling_rate=400,
    )
    res = process_exam(exam, cfg)
    assert not res.success
    lead_skips = [s for s in res.all_skips() if s.level == "lead"]
    # skipped.jsonl attributes each lead-level skip to its exam and lead.
    assert {(s.exam_id, s.lead) for s in lead_skips} == {("evflat", 0), ("evflat", 1)}


def test_process_exam_turning_points(synthetic_ecg_clean):
    cfg = DatasetConfig.model_validate(
        {
            "dataset_source": "code15",
            "source_variant": "filtered_400hz",
            "sampling_rate": 400,
            "graph_leads": [0, 1],
            "node_reduction": {
                "method": "turning_points",
                "turning_points": {"cutoff_hz": 40.0, "amplitude_source": "original"},
            },
        }
    )
    exam = ExamSample(
        exam_id="tp0",
        patient_id="p",
        strat_fold=1,
        labels=np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8),
        label_names=("1dAVb", "RBBB", "LBBB", "SB", "AF", "ST"),
        label_taxonomy="code15_6class",
        signal=np.stack([synthetic_ecg_clean] * 2, axis=0).astype(np.float32),
        sampling_rate=400,
    )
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


def _tp_exam(n_samples: int, *, exam_id: str) -> ExamSample:
    return ExamSample(
        exam_id=exam_id,
        patient_id="p",
        strat_fold=1,
        labels=np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8),
        label_names=("1dAVb", "RBBB", "LBBB", "SB", "AF", "ST"),
        label_taxonomy="code15_6class",
        signal=np.zeros((1, n_samples), dtype=np.float32),
        sampling_rate=400,
    )


def test_process_exam_turning_points_short_lead_skips_cleanly():
    """A lead shorter than sosfiltfilt's padlen must skip, not crash.

    For a 4th-order Butterworth, scipy pads by edge=15 and needs len>15, so
    length 15 is too short and length 16 is the first valid length.
    process_exam must produce a clean lead-level
    'signal_too_short_for_filter' skip and never trip the defensive catch-all.
    """
    cfg = DatasetConfig.model_validate(
        {
            "dataset_source": "code15",
            "source_variant": "filtered_400hz",
            "sampling_rate": 400,
            "graph_leads": [0],
            "node_reduction": {"method": "turning_points", "turning_points": {"cutoff_hz": 40.0}},
        }
    )

    res15 = process_exam(_tp_exam(15, exam_id="tp15"), cfg)
    reasons15 = {s.reason for s in res15.all_skips()}
    assert "signal_too_short_for_filter" in reasons15
    assert "exam_unexpected_error" not in reasons15

    res16 = process_exam(_tp_exam(16, exam_id="tp16"), cfg)
    reasons16 = {s.reason for s in res16.all_skips()}
    assert "signal_too_short_for_filter" not in reasons16
    assert "exam_unexpected_error" not in reasons16


def test_process_exam_x_axis_time_changes_topology_only(synthetic_ecg_noisy):
    """graph.x_axis='time' must flow through to the VG and change only edge_index.

    Turning-point nodes are non-uniformly spaced, so the time-axis visibility
    geometry differs from the index-axis one for at least one beat, while node
    arrays (features, times, sample mapping) are byte-identical between the
    two builds. The noisy fixture is required: the noise-free synthetic beat
    is smooth enough that both axes happen to yield identical topologies.
    """

    def _build(x_axis: str) -> ExamResult:
        cfg = DatasetConfig.model_validate(
            {
                "dataset_source": "code15",
                "source_variant": "filtered_400hz",
                "sampling_rate": 400,
                "graph_leads": [0],
                "graph": {"x_axis": x_axis},
                "node_reduction": {
                    "method": "turning_points",
                    "turning_points": {"cutoff_hz": 40.0, "max_gap_ms": 80.0},
                },
            }
        )
        exam = ExamSample(
            exam_id="xt0",
            patient_id="p",
            strat_fold=1,
            labels=np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8),
            label_names=("1dAVb", "RBBB", "LBBB", "SB", "AF", "ST"),
            label_taxonomy="code15_6class",
            signal=np.stack([synthetic_ecg_noisy], axis=0).astype(np.float32),
            sampling_rate=400,
        )
        res = process_exam(exam, cfg)
        assert res.success
        return res

    index_graphs = _all_graphs(_build("index"))
    time_graphs = _all_graphs(_build("time"))
    assert len(index_graphs) == len(time_graphs) > 0

    any_topology_differs = False
    for gi, gt in zip(index_graphs, time_graphs, strict=True):
        np.testing.assert_array_equal(gi.node_x, gt.node_x)
        np.testing.assert_array_equal(gi.node_t, gt.node_t)
        np.testing.assert_array_equal(gi.node_original_sample, gt.node_original_sample)
        if gi.edge_index.shape != gt.edge_index.shape or not np.array_equal(
            gi.edge_index, gt.edge_index
        ):
            any_topology_differs = True
        if gt.edge_index.shape[1] > 0:
            assert bool(np.all(gt.edge_index[0] < gt.edge_index[1]))
    assert any_topology_differs, (
        "x_axis='time' produced identical topology to 'index' on every beat; "
        "the axis is not reaching the visibility build"
    )
