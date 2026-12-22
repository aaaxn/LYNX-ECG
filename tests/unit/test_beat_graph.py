from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
from ts2vg import NaturalVG

from lynx_ecg.config.dataset import DatasetConfig, load_config
from lynx_ecg.data.exam import process_exam
from lynx_ecg.data.filename import derive_dataset_filename
from lynx_ecg.data.qa import validate_dataset
from lynx_ecg.data.reduction import beat_anchors, select_beat_nodes
from lynx_ecg.data.rpeaks import (
    BEAT_SPAN_OVERFLOW,
    MAX_BEAT_SPAN,
    detect_global_vcg_peaks,
    global_beat_spans,
)
from lynx_ecg.data.sources import CODE_6CLASS_LABEL_NAMES, ExamSample
from lynx_ecg.data.visibility import dual_visibility_edges, upper_visibility_edges
from tests.fixtures.synthetic_ecg import synthetic_ecg
from tests.fixtures.synthetic_graph_hdf5 import write_exams

pytestmark = pytest.mark.unit


def _exact_nvg(t: np.ndarray, y: np.ndarray) -> set[tuple[int, int]]:
    ti, yi = [int(v) for v in t], [int(v) for v in y]
    return {
        (i, j)
        for i in range(len(ti))
        for j in range(i + 1, len(ti))
        if all(
            Fraction(yi[k])
            < Fraction(yi[i]) + Fraction(yi[j] - yi[i], ti[j] - ti[i]) * (ti[k] - ti[i])
            for k in range(i + 1, j)
        )
    }


def test_nvg_and_dual_nvg_match_rational_and_ts2vg_oracles() -> None:
    rng = np.random.default_rng(123)

    def rand_g(k: int):
        t = np.sort(rng.choice(500, size=k, replace=False)).astype(np.uint16)
        return t, rng.integers(-5000, 5000, size=k, dtype=np.int16)

    mixed = [
        (np.array([0, 32767, 65535], np.uint16), np.array([-32767, 0, 32767], np.int16)),
        (np.array([0, 100, 200, 300], np.uint16), np.array([1000, -1000, -1000, 1000], np.int16)),
        *(rand_g(int(rng.integers(5, 21))) for _ in range(10)),
    ]
    for group in (mixed, [rand_g(20) for _ in range(8)]):
        t_all = np.concatenate([t for t, _ in group])
        y_all = np.concatenate([y for _, y in group])
        ptr = np.concatenate([[0], np.cumsum([t.size for t, _ in group], dtype=np.int64)])
        e_up, c_up = upper_visibility_edges(t_all, y_all, ptr)
        e_du, c_du = dual_visibility_edges(t_all, y_all, ptr)
        up_p, du_p = np.concatenate([[0], np.cumsum(c_up)]), np.concatenate([[0], np.cumsum(c_du)])
        for i, (t, y) in enumerate(group):
            exp_up, exp_lo = _exact_nvg(t, y), _exact_nvg(t, -y.astype(np.int64))
            got_up = {(int(e_up[0, j]), int(e_up[1, j])) for j in range(up_p[i], up_p[i + 1])}
            got_du = {(int(e_du[0, j]), int(e_du[1, j])) for j in range(du_p[i], du_p[i + 1])}
            assert got_up == exp_up and got_du == (exp_up | exp_lo)
            tf, yf = t.astype(np.float64), y.astype(np.float64)
            vg_up = {tuple(sorted(e)) for e in NaturalVG().build(yf, xs=tf).edges}
            vg_lo = {tuple(sorted(e)) for e in NaturalVG().build(-yf, xs=tf).edges}
            assert got_up == vg_up and got_du == (vg_up | vg_lo)


def test_global_vcg_vw_pip_roundtrip_and_filenames(tmp_path: Path) -> None:
    sig = synthetic_ecg()
    peaks = detect_global_vcg_peaks(sig, tuple(range(12)), sampling_rate=300)
    assert isinstance(peaks, np.ndarray) and peaks.size >= 8
    starts, ends, _, status = global_beat_spans(peaks, sig.shape[1], 300, 0.5, 0.25, 2.0, 20, True)
    assert int(status.min()) >= 0 and np.all(ends > starts)
    over = np.array([100, MAX_BEAT_SPAN + 5000, 2 * MAX_BEAT_SPAN + 10000], np.int64)
    _, _, _, ov = global_beat_spans(over, 3 * MAX_BEAT_SPAN, 300, 0.5, 0.1, 1000.0, 20, True)
    assert BEAT_SPAN_OVERFLOW in ov
    beat = sig[1, int(starts[1]) : int(ends[1]) + 1].astype(np.float64)
    r_loc = int(peaks[1] - starts[1])
    anchors = set(beat_anchors(beat, r_loc, 300, True).tolist())
    assert {r_loc, int(np.argmax(beat)), int(np.argmin(beat))} <= anchors
    sel = select_beat_nodes(beat, 300, 20, 3, r_loc, True, True, -1)
    assert sel.size == 20 and sel[0] == 0 and sel[-1] == beat.size - 1 and r_loc in sel

    smoke_p = Path(__file__).resolve().parents[2] / "configs/dataset/ptbxl_smoke.json"
    assert derive_dataset_filename(load_config(smoke_p)) == (
        "ptbxl__vw_pip__k20-p3-l2__500hz__code6strict__bp0p5-40hz-o4__resample-300hz"
        "__norm-p95med__natural__compactv2-q256-pr0p5__leads-0-1-2-3-4-5-6-7-8-9-10-11__limit-200.h5"
    )
    cfg = DatasetConfig.model_validate(
        {
            "dataset_source": "code100",
            "source_variant": "wfdb",
            "sampling_rate": None,
            "resample_to_hz": 300,
            "graph_leads": list(range(12)),
            "signal_filter": {"highpass_hz": 0.5, "lowpass_hz": 40.0, "order": 4},
            "amplitude_normalization": {"method": "p95_lead_median"},
        }
    )
    exams = []
    for i in range(2):
        ecg, lab = synthetic_ecg(hr_bpm=65 + 10 * i, seed=i), np.eye(6, dtype=np.uint8)[i]
        s = ExamSample(
            f"ex_{i}", f"p_{i}", i + 1, lab, CODE_6CLASS_LABEL_NAMES, "code100_6class", ecg, 300
        )
        r = process_exam(s, cfg)
        assert r.success and r.metadata and r.batch
        exams.append((r.metadata, r.batch))
    validate_dataset(write_exams(tmp_path / derive_dataset_filename(cfg), cfg, exams), workers=1)


def test_process_exam_invariance_polarity_and_skips() -> None:
    clean = synthetic_ecg(fs=400, hr_bpm=70)[0]
    flat = np.zeros_like(clean)

    def _cfg(leads, **ov):
        base = {
            "dataset_source": "code15",
            "source_variant": "filtered_400hz",
            "sampling_rate": 400,
        }
        return DatasetConfig.model_validate({**base, "graph_leads": leads, **ov})

    def _ex(eid, sig, n):
        arr = np.stack([sig] * n).astype(np.float32)
        return ExamSample(
            eid,
            "p",
            1,
            np.eye(6, dtype=np.uint8)[0],
            CODE_6CLASS_LABEL_NAMES,
            "code15_6class",
            arr,
            400,
        )

    cfg = _cfg([0, 1, 2], amplitude_normalization={"method": "p95_lead_median"})
    r1 = process_exam(_ex("e0", clean, 3), cfg)
    r2 = process_exam(_ex("e0", clean * 4.0, 3), cfg)
    r_inv = process_exam(_ex("inv", -clean, 3), cfg)
    assert r1.success and r2.success and r_inv.success and r1.batch and r2.batch and r_inv.batch
    np.testing.assert_array_equal(r1.batch.node_t_sample, r2.batch.node_t_sample)
    np.testing.assert_allclose(r1.batch.node_y_q, r2.batch.node_y_q, atol=1)
    np.testing.assert_array_equal(r_inv.batch.exam_lead_polarity, -r1.batch.exam_lead_polarity)

    assert not process_exam(_ex("flat", flat, 3), _cfg([0, 1, 2])).success
    assert [s.reason for s in process_exam(_ex("flat", flat, 3), cfg).skips] == [
        "amplitude_norm_zero_scale"
    ]
    r_nan = process_exam(_ex("nan", np.full_like(clean, np.nan), 3), cfg)
    assert [s.reason for s in r_nan.skips] == ["lead_non_finite"] * 3 + ["exam_no_valid_leads"]
    assert (r_nan.n_leads_seen, r_nan.n_leads_kept) == (3, 0)
    r_oob = process_exam(_ex("oob", clean, 3), _cfg([0, 99]))
    assert r_oob.success and r_oob.n_leads_kept == 1
    assert [(s.lead, s.reason) for s in r_oob.skips] == [(99, "lead_index_out_of_bounds")]
    r_short = process_exam(
        _ex("short", np.zeros(12, np.float32), 1),
        _cfg([0], signal_filter={"highpass_hz": 0.5, "lowpass_hz": 40.0}),
    )
    assert not r_short.success and "exam_unexpected_error" not in {s.reason for s in r_short.skips}
