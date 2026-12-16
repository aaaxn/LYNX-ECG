from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch
from torch_geometric.data import Batch

from config.models import DatasetConfig, load_config
from config.train_models import SubgraphRepresentationConfig
from dataset.builder import process_exam
from dataset.filename import derive_dataset_filename
from dataset.loaders import ExamSample
from dataset.nvg_int import build_dual_nvg_time_int_batch, build_nvg_time_int_batch
from dataset.qa import GraphQAError, validate_dataset
from dataset.vcg_rpeaks import (
    BEAT_SPAN_OVERFLOW,
    MAX_COMPACT_BEAT_SPAN,
    detect_global_vcg_peaks,
    global_beat_spans,
)
from dataset.vw_pip import hybrid_vw_pip_numba, prot5_anchors
from models.hier_model import LynxECGModel
from tests.fixtures.synthetic_graph_hdf5 import write_exams
from training.dataset import ExamGraphDataset
from training.efficiency import graph_reduction_stats
from training.hdf5_meta import assert_test_meta_compatible, read_hdf5_meta
from training.inference import batch_to_forward_kwargs

pytestmark = pytest.mark.unit
REPO_ROOT = Path(__file__).resolve().parents[2]


def _synthetic_ecg(
    *, n_leads: int = 12, fs: int = 300, hr_bpm: float = 72.0, seed: int = 0
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = round(fs * 10.0)
    t = np.arange(n, dtype=np.float64) / float(fs)
    base = np.zeros(n, dtype=np.float64)
    for rt in np.arange(0.5, 9.7, 60.0 / hr_bpm):
        base += 0.15 * np.exp(-0.5 * ((t - (rt - 0.16)) / 0.025) ** 2)
        base -= 0.15 * np.exp(-0.5 * ((t - (rt - 0.025)) / 0.008) ** 2)
        base += 1.20 * np.exp(-0.5 * ((t - rt) / 0.012) ** 2)
        base -= 0.30 * np.exp(-0.5 * ((t - (rt + 0.025)) / 0.010) ** 2)
        base += 0.30 * np.exp(-0.5 * ((t - (rt + 0.24)) / 0.045) ** 2)
    scales, signs = np.linspace(0.6, 1.4, n_leads), np.ones(n_leads)
    if n_leads >= 7:
        signs[3] = signs[6] = -1.0
    return np.stack(
        [
            (signs[i] * scales[i] * base + rng.normal(0.0, 0.005, n)).astype(np.float32)
            for i in range(n_leads)
        ]
    )


def _compact_cfg(*, post_r_fraction: float = 0.5) -> DatasetConfig:
    return DatasetConfig.model_validate(
        {
            "dataset_source": "code100",
            "source_variant": "wfdb",
            "sampling_rate": None,
            "resample_to_hz": 300,
            "graph_leads": list(range(12)),
            "signal_filter": {
                "method": "bandpass_butterworth_zero_phase",
                "highpass_hz": 0.5,
                "lowpass_hz": 40.0,
                "order": 4,
            },
            "amplitude_normalization": {"method": "p95_lead_median"},
            "rpeak_detection": {"method": "global_vcg", "post_r_fraction": post_r_fraction},
        }
    )


def _exact_rational_nvg(t: np.ndarray, y: np.ndarray) -> set[tuple[int, int]]:
    n, edges = t.size, set()
    for i in range(n):
        ti, yi = int(t[i]), int(y[i])
        for j in range(i + 1, n):
            tj, yj = int(t[j]), int(y[j])
            if all(
                Fraction(int(y[k])) < Fraction(yi) + Fraction(yj - yi, tj - ti) * (int(t[k]) - ti)
                for k in range(i + 1, j)
            ):
                edges.add((i, j))
    return edges


def test_nvg_and_dual_nvg_match_exact_rational_including_extremes() -> None:
    rng = np.random.default_rng(123)
    cases = [
        (np.array([0, 32767, 65535], np.uint16), np.array([-32767, 0, 32767], np.int16)),
        (np.array([0, 100, 200, 300], np.uint16), np.array([1000, -1000, -1000, 1000], np.int16)),
    ]
    for _ in range(25):
        k = int(rng.integers(5, 21))
        cases.append(
            (
                np.sort(rng.choice(500, size=k, replace=False)).astype(np.uint16),
                rng.integers(-5000, 5000, size=k, dtype=np.int16),
            )
        )
    t_all, y_all = np.concatenate([t for t, _ in cases]), np.concatenate([y for _, y in cases])
    ptr = np.concatenate([[0], np.cumsum([t.size for t, _ in cases], dtype=np.int64)])
    e_up, c_up = build_nvg_time_int_batch(t_all, y_all, ptr)
    e_du, c_du = build_dual_nvg_time_int_batch(t_all, y_all, ptr)
    up_ptr, du_ptr = np.concatenate([[0], np.cumsum(c_up)]), np.concatenate([[0], np.cumsum(c_du)])
    for idx, (t, y) in enumerate(cases):
        exp_up = _exact_rational_nvg(t, y)
        exp_lo = _exact_rational_nvg(t, -y.astype(np.int64))
        assert {
            (int(e_up[0, j]), int(e_up[1, j])) for j in range(up_ptr[idx], up_ptr[idx + 1])
        } == exp_up
        assert {
            (int(e_du[0, j]), int(e_du[1, j])) for j in range(du_ptr[idx], du_ptr[idx + 1])
        } == (exp_up | exp_lo)


def test_global_vcg_vw_pip_and_span_overflow_guard() -> None:
    sig = _synthetic_ecg()
    res = detect_global_vcg_peaks(sig, sampling_rate=300.0, graph_leads=tuple(range(12)))
    assert res.peaks.size >= 8
    starts, ends, _, status = global_beat_spans(
        res.peaks, sig.shape[1], 300, 0.5, 0.25, 2.0, 20, True
    )
    assert int(status.min()) >= 0 and np.all(ends > starts)
    _, _, _, overflow = global_beat_spans(
        np.array([100, MAX_COMPACT_BEAT_SPAN + 5000, 2 * MAX_COMPACT_BEAT_SPAN + 10000], np.int64),
        3 * MAX_COMPACT_BEAT_SPAN,
        300,
        0.5,
        0.1,
        1000.0,
        20,
        True,
    )
    assert BEAT_SPAN_OVERFLOW in overflow
    beat = sig[1, int(starts[1]) : int(ends[1]) + 1].astype(np.float64)
    r_local = int(res.peaks[1] - starts[1])
    anchors = prot5_anchors(beat, r_local, 300.0, True)
    assert (
        r_local in anchors and int(np.argmax(beat)) in anchors and int(np.argmin(beat)) in anchors
    )
    sel = hybrid_vw_pip_numba(beat, r_local, 20, 3, 0, True, 300.0, 0)
    assert sel.size == 20 and sel[0] == 0 and sel[-1] == beat.size - 1 and r_local in sel


def test_compact_v2_end_to_end_qa_loader_parity_and_lynx_v3(tmp_path: Path) -> None:
    cfg = _compact_cfg(post_r_fraction=0.5)
    names = ("1dAVb", "RBBB", "LBBB", "SB", "AF", "ST")
    samples = [
        ExamSample(
            f"ex_{i}",
            f"p_{i}",
            i + 1,
            np.eye(6, dtype=np.uint8)[i],
            names,
            "code100_6class",
            _synthetic_ecg(hr_bpm=65.0 + 10 * i, seed=i),
            300,
        )
        for i in range(4)
    ]

    def _build(path: Path, c: DatasetConfig, batch: list[ExamSample]) -> None:
        exams = [
            (r.metadata, r.compact)
            for s in batch
            for r in [process_exam(s, c)]
            if r.success and r.metadata and r.compact
        ]
        write_exams(path, c, exams)

    h5_path = tmp_path / derive_dataset_filename(cfg)
    _build(h5_path, cfg, samples)
    validate_dataset(h5_path, workers=1, per_graph=True)

    ds = ExamGraphDataset(
        h5_path, [0, 1, 2, 3], num_leads=12, subgraph_representation=SubgraphRepresentationConfig()
    )
    packed, pyg = (
        ds.__getitems__([0, 1, 2, 3]).to("cpu"),
        Batch.from_data_list([ds[i] for i in range(4)]),
    )
    for field in (
        "x",
        "edge_index",
        "edge_attr",
        "subgraph_node_batch",
        "subgraph_lead",
        "subgraph_exam",
        "node_rpeak_t",
        "beat_feat",
        "beat_rpeak_t",
    ):
        torch.testing.assert_close(getattr(packed, field), getattr(pyg, field))

    model = LynxECGModel(
        num_classes=6,
        num_leads=12,
        hidden_channels=32,
        beat_encoder_layers=1,
        beat_encoder_mlp_hidden=64,
        beat_encoder_heads=4,
        axial_layers=1,
        axial_lead_layers=1,
        axial_heads=4,
    )
    out = model(**batch_to_forward_kwargs(packed))
    assert out.logits.shape == (4, 6) and torch.isfinite(out.logits).all()
    out.logits.sum().backward()
    assert graph_reduction_stats(ds)["edges_per_beat"]["mean"] > 20
    ds.close()

    h5_other = tmp_path / "other.h5"
    _build(h5_other, _compact_cfg(post_r_fraction=0.55), samples[:2])
    with pytest.raises(ValueError, match="compact_v2_spec"):
        assert_test_meta_compatible(read_hdf5_meta(h5_path), read_hdf5_meta(h5_other))
    with h5py.File(h5_path, "r+") as f:
        f["node_t_sample"][1] = f["node_t_sample"][0]
    with pytest.raises(GraphQAError):
        validate_dataset(h5_path, workers=1, per_graph=True)

    for cfg_path in sorted((REPO_ROOT / "configs/dataset/vw_pip").glob("*.json")):
        loaded = load_config(cfg_path)
        assert (
            loaded.graph.storage == "compact_nodes_v2"
            and "compactv2-q256-pr0p5" in derive_dataset_filename(loaded)
        )
