from __future__ import annotations

import numpy as np
import pytest

from config.models import DatasetConfig
from dataset.builder import process_exam
from dataset.loaders import ExamSample
from dataset.records import ExamResult

pytestmark = pytest.mark.integration


def _cfg(*, graph_leads: list[int], **overrides) -> DatasetConfig:
    return DatasetConfig.model_validate(
        {
            "dataset_source": "code15",
            "source_variant": "filtered_400hz",
            "sampling_rate": 400,
            "graph_leads": graph_leads,
            "rpeak_detection": {"method": "global_vcg", "post_r_fraction": 0.5},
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


def test_process_exam_clean_polarity_and_gain_invariance(
    synthetic_ecg_clean, synthetic_ecg_inverted
):
    cfg = _cfg(graph_leads=[0, 1, 2], amplitude_normalization={"method": "p95_lead_median"})
    r1 = process_exam(_exam("e0", synthetic_ecg_clean, n_leads=3), cfg)
    r2 = process_exam(_exam("e0", synthetic_ecg_clean * 4.0, n_leads=3), cfg)
    assert (
        isinstance(r1, ExamResult)
        and r1.success
        and r1.compact is not None
        and r2.compact is not None
    )
    assert int(r1.compact.beats_per_exam[0]) >= 3
    assert int(r1.compact.graphs_per_exam[0]) == 3 * int(r1.compact.beats_per_exam[0])
    assert int(r1.compact.graph_n_nodes.max()) <= 20
    np.testing.assert_array_equal(r1.compact.node_t_sample, r2.compact.node_t_sample)
    np.testing.assert_allclose(r1.compact.node_y_q, r2.compact.node_y_q, atol=1)

    r_inv = process_exam(_exam("inv", synthetic_ecg_inverted, n_leads=3), cfg)
    assert r_inv.success and r_inv.compact is not None
    np.testing.assert_array_equal(r_inv.compact.exam_lead_polarity, -r1.compact.exam_lead_polarity)


def test_process_exam_skips_flat_oob_and_short_signals(synthetic_ecg_clean, synthetic_ecg_flat):
    assert not process_exam(
        _exam("flat", synthetic_ecg_flat, n_leads=3), _cfg(graph_leads=[0, 1, 2])
    ).success
    r_norm = process_exam(
        _exam("flat", synthetic_ecg_flat, n_leads=3),
        _cfg(graph_leads=[0, 1, 2], amplitude_normalization={"method": "p95_lead_median"}),
    )
    assert [s.reason for s in r_norm.all_skips()] == ["amplitude_norm_zero_scale"]

    r_oob = process_exam(_exam("oob", synthetic_ecg_clean, n_leads=3), _cfg(graph_leads=[0, 99]))
    leads = {ld.lead: ld for ld in r_oob.leads}
    assert r_oob.success and leads[0].valid and not leads[99].valid
    assert any(s.reason == "lead_index_out_of_bounds" for s in leads[99].skips)

    r_short = process_exam(
        _exam("short", np.zeros(12, dtype=np.float32), n_leads=1),
        _cfg(
            graph_leads=[0],
            signal_filter={
                "method": "bandpass_butterworth_zero_phase",
                "highpass_hz": 0.5,
                "lowpass_hz": 40.0,
            },
        ),
    )
    assert not r_short.success and "exam_unexpected_error" not in {
        s.reason for s in r_short.all_skips()
    }
