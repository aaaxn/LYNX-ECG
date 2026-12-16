from __future__ import annotations

import importlib.util
import json
from fractions import Fraction
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch
from pydantic import ValidationError
from torch_geometric.data import Batch

from config.models import DatasetConfig, canonical_config_dict, load_config
from config.train_models import AugmentConfig, SubgraphRepresentationConfig
from dataset.builder import process_exam
from dataset.filename import derive_dataset_filename
from dataset.hdf5_writer import COMPACT_V2_BULK_DATASETS, DatasetWriter, next_carry
from dataset.loaders import ExamSample
from dataset.nvg_int import (
    build_dual_nvg_time_int_batch,
    build_nvg_time_int_batch,
    nvg_time_int_count_batch,
    nvg_time_int_fill_local_batch,
)
from dataset.pipeline import SampleBlock, encode_block, load_block_array, process_block
from dataset.qa import GraphQAError, validate_dataset
from dataset.report import exam_counts
from dataset.schema import GraphSlice, is_compact_v2_file, popcount_u16, require_dataset_contract
from dataset.vcg_rpeaks import (
    BEAT_SPAN_OVERFLOW,
    MAX_COMPACT_BEAT_SPAN,
    detect_global_vcg_peaks,
    global_beat_spans,
)
from dataset.visualize import render_smoke_figure
from dataset.vw_pip import (
    hybrid_vw_pip_numba,
    lead_vw_pip_select,
    prot5_anchors,
)
from ecg_artifact_io import staged_artifact
from models.hier_model import LynxECGModel
from training.dataset import ExamGraphDataset, GraphIndexArrays
from training.efficiency import graph_reduction_stats
from training.hdf5_meta import assert_test_meta_compatible, read_hdf5_meta

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[2]


def _synthetic_ecg(
    *,
    n_leads: int = 12,
    fs: int = 300,
    duration_sec: float = 10.0,
    hr_bpm: float = 72.0,
    seed: int = 0,
) -> np.ndarray:
    """Create a deterministic multi-lead synthetic ECG with P, QRS, T waves."""
    rng = np.random.default_rng(seed)
    n_samples = round(fs * duration_sec)
    t = np.arange(n_samples, dtype=np.float64) / float(fs)
    rr = 60.0 / hr_bpm
    r_times = np.arange(0.5, duration_sec - 0.3, rr)

    base = np.zeros(n_samples, dtype=np.float64)
    for rt in r_times:
        base += 0.15 * np.exp(-0.5 * ((t - (rt - 0.16)) / 0.025) ** 2)
        base -= 0.15 * np.exp(-0.5 * ((t - (rt - 0.025)) / 0.008) ** 2)
        base += 1.20 * np.exp(-0.5 * ((t - rt) / 0.012) ** 2)
        base -= 0.30 * np.exp(-0.5 * ((t - (rt + 0.025)) / 0.010) ** 2)
        base += 0.30 * np.exp(-0.5 * ((t - (rt + 0.24)) / 0.045) ** 2)

    scales = np.linspace(0.6, 1.4, n_leads)
    signs = np.ones(n_leads)
    if n_leads >= 7:
        signs[3] = -1.0
        signs[6] = -1.0
    sig = np.empty((n_leads, n_samples), dtype=np.float32)
    for ld in range(n_leads):
        sig[ld] = (signs[ld] * scales[ld] * base + rng.normal(0.0, 0.005, n_samples)).astype(
            np.float32
        )
    return sig


def _compact_v2_config(
    *,
    leads: list[int] | None = None,
    quant_scale: int = 256,
    post_r_fraction: float = 0.55,
) -> DatasetConfig:
    return DatasetConfig.model_validate(
        {
            "dataset_source": "code100",
            "source_variant": "wfdb",
            "sampling_rate": None,
            "resample_to_hz": 300,
            "graph_leads": list(range(12)) if leads is None else leads,
            "signal_filter": {
                "method": "bandpass_butterworth_zero_phase",
                "highpass_hz": 0.5,
                "lowpass_hz": 40.0,
                "order": 4,
            },
            "amplitude_normalization": {"method": "p95_lead_median"},
            "node_reduction": {
                "method": "vw_pip",
                "vw_pip": {
                    "target_nodes": 20,
                    "pip_steps": 3,
                    "metric": "l2",
                    "protect_p_t": True,
                },
            },
            "graph": {
                "type": "natural",
                "x_axis": "time_int",
                "storage": "compact_nodes_v2",
                "amplitude_quant_scale": quant_scale,
            },
            "rpeak_detection": {
                "method": "global_vcg",
                "polarity_mode": "auto",
                "post_r_fraction": post_r_fraction,
            },
            "build": {"jobs": 1, "compression": "lzf"},
        }
    )


def _exact_rational_nvg(t: np.ndarray, y: np.ndarray) -> set[tuple[int, int]]:
    n = t.size
    edges: set[tuple[int, int]] = set()
    for i in range(n - 1):
        edges.add((i, i + 1))
        for j in range(i + 2, n):
            ti, tj = int(t[i]), int(t[j])
            yi, yj = int(y[i]), int(y[j])
            visible = True
            for k in range(i + 1, j):
                tk, yk = int(t[k]), int(y[k])
                rhs = Fraction(yi) + Fraction(yj - yi, tj - ti) * (tk - ti)
                if Fraction(yk) >= rhs:
                    visible = False
                    break
            if visible:
                edges.add((i, j))
    return edges


def _write_compact_h5(
    h5_path: Path, samples: list[ExamSample], config: DatasetConfig, tmp_path: Path
) -> None:
    label_names = samples[0].label_names
    label_taxonomy = samples[0].label_taxonomy
    block_dir = tmp_path / "block0"
    out = process_block(
        SampleBlock(tuple(samples)),
        config,
        label_names,
        label_taxonomy,
        block_dir,
        "unit_test_block",
    )
    with (
        staged_artifact(h5_path, overwrite=True) as staged,
        DatasetWriter(
            staged,
            config=config,
            label_taxonomy=label_taxonomy,
            label_names=label_names,
            created_by_version="test",
            overwrite=True,
        ) as writer,
    ):
        assert out.compact
        assert (
            out.exam_scale is not None
            and out.exam_lead_mask is not None
            and out.exam_lead_polarity is not None
            and out.exam_n_edges is not None
            and out.beats_per_exam is not None
            and out.nodes_per_exam is not None
        )
        writer.append_compact_exams(
            exam_ids=out.exam_ids,
            patient_ids=out.patient_ids,
            strat_folds=out.strat_folds,
            labels=out.labels,
            source_rates=out.source_rates,
            exam_scale=out.exam_scale,
            exam_lead_mask=out.exam_lead_mask,
            exam_lead_polarity=out.exam_lead_polarity,
            exam_n_edges=out.exam_n_edges,
            beats_per_exam=out.beats_per_exam,
            graphs_per_exam=out.graphs_per_exam,
            nodes_per_exam=out.nodes_per_exam,
            beat_start=load_block_array(out.directory, "beat_start"),
            beat_end=load_block_array(out.directory, "beat_end"),
            beat_rpeak=load_block_array(out.directory, "beat_rpeak"),
        )
        for name, n_rows in out.rows.items():
            writer.columns[name].n_rows += n_rows
        carries = {name: col.carry for name, col in writer.columns.items()}
        next_carries = {
            name: next_carry(carries[name], load_block_array(out.directory, name), axis)
            if out.rows[name]
            else carries[name]
            for name, axis in COMPACT_V2_BULK_DATASETS.items()
        }
        encoded = encode_block(
            out.directory, carries, config.build.compression, COMPACT_V2_BULK_DATASETS
        )
        for name, (sizes, masks) in encoded.items():
            if sizes.size:
                payloads = (out.directory / f"{name}.chunks").read_bytes()
                writer.columns[name].write(payloads, sizes, masks)
        for name, carry in next_carries.items():
            writer.columns[name].carry = carry


def test_nvg_time_int_matches_exact_rational_including_extremes() -> None:
    rng = np.random.default_rng(42)
    t_parts, y_parts, counts = [], [], []
    t_ext = np.array([0, 1, 1200, 10000, 32768, 65534, 65535], dtype=np.uint16)
    y_ext = np.array([-32767, 32767, -32767, 0, 32767, -32767, 32767], dtype=np.int16)
    t_parts.append(t_ext)
    y_parts.append(y_ext)
    counts.append(t_ext.size)
    for _ in range(25):
        k = int(rng.integers(2, 24))
        t_g = np.sort(rng.choice(1200, size=k, replace=False)).astype(np.uint16)
        y_g = rng.integers(-32767, 32768, size=k, dtype=np.int16)
        t_parts.append(t_g)
        y_parts.append(y_g)
        counts.append(k)

    t_all = np.concatenate(t_parts)
    y_all = np.concatenate(y_parts)
    node_ptr = np.concatenate([[0], np.cumsum(counts, dtype=np.int64)])
    edge_index, edge_counts = build_nvg_time_int_batch(t_all, y_all, node_ptr)

    assert edge_index.dtype == np.int16
    assert np.array_equal(edge_counts, nvg_time_int_count_batch(t_all, y_all, node_ptr))
    e_ptr = np.concatenate([[0], np.cumsum(edge_counts, dtype=np.int64)])
    for g in range(len(counts)):
        lo, hi = int(node_ptr[g]), int(node_ptr[g + 1])
        elo, ehi = int(e_ptr[g]), int(e_ptr[g + 1])
        got = set(
            zip(edge_index[0, elo:ehi].tolist(), edge_index[1, elo:ehi].tolist(), strict=True)
        )
        exp = _exact_rational_nvg(t_all[lo:hi], y_all[lo:hi])
        assert got == exp
        assert all(u < v for u, v in got)


def test_global_vcg_and_45_55_partition_and_overflow_guard() -> None:
    sig = _synthetic_ecg(n_leads=12, fs=300, duration_sec=10.0, hr_bpm=75.0, seed=1)
    sig[2] = 0.0
    sig[5, 100] = np.nan
    res = detect_global_vcg_peaks(sig, list(range(12)), sampling_rate=300)
    assert hasattr(res, "peaks")
    assert res.peaks.size >= 10
    assert res.used_kors_vcg is True

    starts, ends, _boundary, status = global_beat_spans(
        res.peaks, sig.shape[1], 300, 0.55, 0.25, 4.0, 3, True
    )
    assert np.all(starts <= res.peaks)
    assert np.all(res.peaks <= ends)
    assert np.all(ends[:-1] + 1 == starts[1:])
    assert np.all(status == 0)

    huge_peaks = np.array([100, 70000, 140000], dtype=np.int64)
    _, _, _, huge_status = global_beat_spans(huge_peaks, 150000, 300, 0.55, 0.25, 1000.0, 3, False)
    assert np.any(huge_status == BEAT_SPAN_OVERFLOW)

    res_1 = detect_global_vcg_peaks(sig[:1], [0], sampling_rate=300)
    assert hasattr(res_1, "peaks")
    assert res_1.used_kors_vcg is False
    assert res_1.peaks.size >= 10


def test_hybrid_vw_pip_invariants_including_flat_segment() -> None:
    sig = _synthetic_ecg(n_leads=1, fs=300, duration_sec=2.0, hr_bpm=70.0, seed=7)[0]
    seg = sig[60:320]
    r_loc = int(np.argmax(seg))
    sel = hybrid_vw_pip_numba(seg, 300, 20, 3, r_loc, True, True, -1)
    assert sel.size == 20
    assert sel[0] == 0 and sel[-1] == seg.size - 1
    assert r_loc in sel
    assert np.all(np.diff(sel) > 0)

    flat = np.zeros(200, dtype=np.float32)
    sel_flat = hybrid_vw_pip_numba(flat, 300, 20, 3, 90, True, True, -1)
    assert sel_flat.size == 20
    assert sel_flat[0] == 0 and sel_flat[-1] == 199
    assert 90 in sel_flat
    assert np.all(np.diff(sel_flat) > 0)


def test_v1_canonical_config_json_unchanged_and_v2_validation() -> None:
    v1_path = (
        REPO_ROOT / "configs/dataset/turning_points/code100_tp_40hz_12lead_mgap80_bp_norm.json"
    )
    v1_cfg = load_config(v1_path)
    assert not v1_cfg.is_compact_v2
    d = canonical_config_dict(v1_cfg)
    assert "vw_pip" not in d["node_reduction"]
    assert "storage" not in d["graph"]
    assert "amplitude_quant_scale" not in d["graph"]
    assert "post_r_fraction" not in d["rpeak_detection"]

    v2_path = (
        REPO_ROOT / "configs/dataset/vw_pip/code100_vw_pip_k20_p3_l2_compact_v2_bp05_40_norm.json"
    )
    for rel in (
        "configs/dataset/vw_pip/code100_vw_pip_k20_p3_l2_compact_v2_bp05_40_norm.json",
        "configs/dataset/vw_pip/codetest_vw_pip_k20_p3_l2_compact_v2_bp05_40_norm.json",
        "configs/dataset/vw_pip/ptbxl_vw_pip_k20_p3_l2_compact_v2_bp05_40_norm_code6strict.json",
    ):
        v2_cfg = load_config(REPO_ROOT / rel)
        assert v2_cfg.is_compact_v2
        assert "compactv2-q256-pr0p5" in derive_dataset_filename(v2_cfg)

    bad = json.loads(v2_path.read_text())
    bad["graph"]["x_axis"] = "index"
    with pytest.raises(ValidationError):
        DatasetConfig.model_validate(bad)

    bad_leads = json.loads(v2_path.read_text())
    bad_leads["graph_leads"] = list(range(17))
    with pytest.raises(ValidationError):
        DatasetConfig.model_validate(bad_leads)

    bad_pol = json.loads(v2_path.read_text())
    bad_pol["rpeak_detection"]["polarity_mode"] = "positive"
    with pytest.raises(ValidationError):
        DatasetConfig.model_validate(bad_pol)

    bad_q = json.loads(v2_path.read_text())
    bad_q["graph"]["amplitude_quant_scale"] = 4096
    with pytest.raises(ValidationError):
        DatasetConfig.model_validate(bad_q)


def test_compact_v2_end_to_end_qa_loader_parity_and_lynx_v2(tmp_path: Path) -> None:
    config = _compact_v2_config()
    label_names = ("1dAVb", "RBBB", "LBBB", "SB", "AF", "ST")
    samples = []
    for idx, hr in enumerate((62.0, 75.0, 95.0, 118.0)):
        sig = _synthetic_ecg(n_leads=12, fs=300, duration_sec=10.0, hr_bpm=hr, seed=idx + 10)
        if idx == 1:
            sig[4] = 0.0
        labels = np.zeros(6, dtype=np.uint8)
        labels[idx % 6] = 1
        samples.append(
            ExamSample(
                exam_id=f"ex_{idx}",
                patient_id=f"pat_{idx}",
                strat_fold=idx + 1,
                labels=labels,
                label_names=label_names,
                label_taxonomy="code6",
                signal=sig,
                sampling_rate=300,
            )
        )

    flat_exam = ExamSample(
        exam_id="ex_flat",
        patient_id="pat_flat",
        strat_fold=1,
        labels=np.zeros(6, dtype=np.uint8),
        label_names=label_names,
        label_taxonomy="code6",
        signal=np.zeros((12, 3000), dtype=np.float32),
        sampling_rate=300,
    )
    assert not process_exam(flat_exam, config).success

    h5_path = tmp_path / "compact_v2.h5"
    _write_compact_h5(h5_path, samples, config, tmp_path)

    validate_dataset(h5_path, workers=1, per_graph=True)
    meta = read_hdf5_meta(h5_path)
    assert meta.total_exams == 4
    assert meta.graph_x_axis == "time_int"
    assert meta.node_reduction["method"] == "vw_pip"
    with h5py.File(h5_path, "r") as f:
        assert is_compact_v2_file(f)
        assert require_dataset_contract(f, h5_path).is_compact_v2
        sl = GraphSlice.from_hdf5(f, 0)
        assert sl.node_x.shape == (sl.reduced_num_nodes, 2)
        assert sl.edge_index.shape[0] == 2 and sl.edge_index.shape[1] >= sl.reduced_num_nodes - 1
        fig = render_smoke_figure(f)
        assert fig is not None
        import matplotlib.pyplot as plt

        plt.close(fig)

    arrays = GraphIndexArrays.from_hdf5(h5_path, beat_timing=True)
    ds = ExamGraphDataset(h5_path, [0, 1, 2, 3], num_leads=12, arrays=arrays, beat_timing=True)
    assert ds.packed
    assert np.all(ds.effective_edges_per_exam() > 0)

    packed = ds.__getitems__([0, 1, 2, 3])
    assert not isinstance(packed, list)
    hier_packed = packed.to("cpu")
    pyg_batch = Batch.from_data_list([ds[i] for i in range(4)])

    assert torch.equal(hier_packed.x, pyg_batch.x)
    assert torch.equal(hier_packed.edge_index, pyg_batch.edge_index)
    assert torch.equal(hier_packed.edge_attr, pyg_batch.edge_attr)
    assert torch.equal(hier_packed.subgraph_node_batch, pyg_batch.subgraph_node_batch)
    assert torch.equal(hier_packed.super_edge_index, pyg_batch.super_edge_index)
    assert torch.equal(hier_packed.super_edge_step, pyg_batch.super_edge_step)
    assert torch.equal(hier_packed.subgraph_lead, pyg_batch.subgraph_lead)
    assert torch.equal(hier_packed.subgraph_exam, pyg_batch.subgraph_exam)
    assert torch.equal(hier_packed.subgraph_beat, pyg_batch.subgraph_beat)
    assert torch.equal(hier_packed.y, pyg_batch.y)
    assert hier_packed.node_rpeak_t is not None and pyg_batch.node_rpeak_t is not None
    assert torch.equal(hier_packed.node_rpeak_t, pyg_batch.node_rpeak_t)
    assert hier_packed.beat_feat is not None and pyg_batch.beat_feat is not None
    assert torch.equal(hier_packed.beat_feat, pyg_batch.beat_feat)
    assert hier_packed.beat_rpeak_t is not None and pyg_batch.beat_rpeak_t is not None
    assert torch.equal(hier_packed.beat_rpeak_t, pyg_batch.beat_rpeak_t)

    stats = graph_reduction_stats(ds)
    assert "edges_per_beat" in stats and "nodes_per_exam" in stats

    model = LynxECGModel(
        num_classes=6,
        num_leads=12,
        hidden_channels=32,
        in_channels=2,
        edge_dim=2,
        beat_encoder="gine",
        beat_encoder_layers=3,
        beat_encoder_mlp_hidden=64,
        node_rpeak_time=True,
        phase1_readout="regional",
    )
    out = model(
        hier_packed.x,
        hier_packed.edge_index,
        hier_packed.edge_attr,
        hier_packed.subgraph_node_batch,
        hier_packed.super_edge_index,
        hier_packed.super_edge_step,
        hier_packed.subgraph_lead,
        hier_packed.subgraph_exam,
        batch_size=hier_packed.num_graphs,
        subgraph_beat=hier_packed.subgraph_beat,
        node_rpeak_t=hier_packed.node_rpeak_t,
        beat_feat=hier_packed.beat_feat,
        beat_rpeak_t=hier_packed.beat_rpeak_t,
        max_lead_beats=hier_packed.max_lead_beats,
    )
    logits = out.logits
    assert logits.shape == (4, 6)
    assert torch.isfinite(logits).all()
    logits.sum().backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())

    ds_aug = ExamGraphDataset(
        h5_path,
        [0, 1, 2, 3],
        num_leads=12,
        arrays=arrays,
        beat_timing=True,
        augment=AugmentConfig(
            lead_dropout_p=0.5,
            lead_dropout_max=2,
            amplitude_scale=(0.8, 1.2),
            amplitude_noise_std=0.01,
        ),
    )
    aug_batch = ds_aug.__getitems__([0, 1, 2, 3])
    assert not isinstance(aug_batch, list)
    assert aug_batch.to("cpu").x.shape[1] == 2

    ds_sym = ExamGraphDataset(
        h5_path,
        [0, 1],
        num_leads=12,
        arrays=arrays,
        symmetrize_edges=True,
        subgraph_representation=SubgraphRepresentationConfig(adjacency="temporal_chain"),
    )
    assert not ds_sym.packed
    item0 = ds_sym[0]
    assert item0.edge_index.shape[1] == 2 * int(
        (arrays.graph_n_nodes[: arrays.exam_to_graph_end[0]] - 1).sum()
    )  # type: ignore[index]

    ds.close()
    ds_aug.close()
    ds_sym.close()


def test_compact_v2_qa_rejects_corruptions(tmp_path: Path) -> None:
    config = _compact_v2_config()
    sig = _synthetic_ecg(n_leads=12, fs=300, duration_sec=8.0, hr_bpm=72.0, seed=99)
    sample = ExamSample(
        exam_id="ex_qa",
        patient_id="pat_qa",
        strat_fold=1,
        labels=np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8),
        label_names=("1dAVb", "RBBB", "LBBB", "SB", "AF", "ST"),
        label_taxonomy="code6",
        signal=sig,
        sampling_rate=300,
    )
    h5_path = tmp_path / "qa_corrupt.h5"
    _write_compact_h5(h5_path, [sample], config, tmp_path)
    validate_dataset(h5_path, workers=1, per_graph=True)

    with h5py.File(h5_path, "r+") as f:
        orig_e = int(f["exam_n_edges"][0])
        f["exam_n_edges"][0] = orig_e + 1
    with pytest.raises(GraphQAError, match="exam_n_edges"):
        validate_dataset(h5_path, workers=1, per_graph=True)
    with h5py.File(h5_path, "r+") as f:
        f["exam_n_edges"][0] = orig_e

    with h5py.File(h5_path, "r+") as f:
        orig_t1 = int(f["node_t_sample"][1])
        f["node_t_sample"][1] = f["node_t_sample"][0]
    with pytest.raises(GraphQAError, match="strictly increase"):
        validate_dataset(h5_path, workers=1, per_graph=True)
    with h5py.File(h5_path, "r+") as f:
        f["node_t_sample"][1] = orig_t1

    with h5py.File(h5_path, "r+") as f:
        orig_y0 = int(f["node_y_q"][0])
        f["node_y_q"][0] = -32768
    with pytest.raises(GraphQAError, match="-32768"):
        validate_dataset(h5_path, workers=1, per_graph=True)
    with h5py.File(h5_path, "r+") as f:
        f["node_y_q"][0] = orig_y0

    with h5py.File(h5_path, "r+") as f:
        orig_mask = int(f["exam_lead_mask"][0])
        f["exam_lead_mask"][0] = orig_mask | (1 << 12)
    with pytest.raises(ValueError, match="exam_lead_mask"):
        validate_dataset(h5_path, workers=1, per_graph=True)
    with h5py.File(h5_path, "r+") as f:
        f["exam_lead_mask"][0] = orig_mask

    with h5py.File(h5_path, "r+") as f:
        orig_bs1 = int(f["beat_start"][1])
        f["beat_start"][1] = orig_bs1 + 1
    with pytest.raises(GraphQAError, match="gapless"):
        validate_dataset(h5_path, workers=1, per_graph=True)
    with h5py.File(h5_path, "r+") as f:
        f["beat_start"][1] = orig_bs1

    with h5py.File(h5_path, "r+") as f:
        orig_t0 = int(f["node_t_sample"][0])
        f["node_t_sample"][0] = 1
    with pytest.raises(GraphQAError, match="anchor"):
        validate_dataset(h5_path, workers=1, per_graph=True)
    with h5py.File(h5_path, "r+") as f:
        f["node_t_sample"][0] = orig_t0

    validate_dataset(h5_path, workers=1, per_graph=True)
    assert MAX_COMPACT_BEAT_SPAN == 65535


def test_audit_regressions_gapless_nan_overflow_bounds_and_fingerprint(tmp_path: Path) -> None:
    label_names = ("1dAVb", "RBBB", "LBBB", "SB", "AF", "ST")

    n_samples = 1800
    fs = 300
    t = np.arange(n_samples, dtype=np.float64) / float(fs)
    pulse_samples = [100, 400, 473, 546, 846, 1146, 1446]
    wave = np.zeros(n_samples, dtype=np.float64)
    for p in pulse_samples:
        wave += 1.5 * np.exp(-0.5 * ((t - p / fs) / 0.010) ** 2)
    sig_gap = np.tile(wave.astype(np.float32), (12, 1))
    sample_gap = ExamSample(
        exam_id="ex_gap",
        patient_id="pat_gap",
        strat_fold=1,
        labels=np.zeros(6, dtype=np.uint8),
        label_names=label_names,
        label_taxonomy="code6",
        signal=sig_gap,
        sampling_rate=300,
    )
    cfg = _compact_v2_config()
    res_gap = process_exam(sample_gap, cfg)
    assert res_gap.success and res_gap.compact is not None
    bs, be = res_gap.compact.beat_start, res_gap.compact.beat_end
    assert int(bs[0]) == 0
    assert int(be[-1]) == n_samples - 1
    assert np.all(bs[1:].astype(np.int64) == be[:-1].astype(np.int64) + 1)
    assert exam_counts(res_gap)["n_beats_skipped"] >= 1

    sig_nan = _synthetic_ecg(n_leads=12, fs=300, duration_sec=10.0, hr_bpm=72.0, seed=21)
    sig_nan[5, 500] = np.nan
    sample_nan = ExamSample(
        exam_id="ex_nan1",
        patient_id="pat_nan1",
        strat_fold=1,
        labels=np.array([0, 1, 0, 0, 0, 0], dtype=np.uint8),
        label_names=label_names,
        label_taxonomy="code6",
        signal=sig_nan,
        sampling_rate=300,
    )
    res_nan = process_exam(sample_nan, cfg)
    assert res_nan.success and res_nan.compact is not None
    assert int(popcount_u16(res_nan.compact.exam_lead_mask)[0]) == 11
    assert any(s.reason == "lead_non_finite" and s.lead == 5 for s in res_nan.all_skips())

    from dataset.schema import MAX_NODES_PER_GRAPH
    from dataset.vw_pip import MAX_COMPACT_NODES_PER_GRAPH

    assert MAX_COMPACT_NODES_PER_GRAPH == MAX_NODES_PER_GRAPH
    long_flat = np.zeros(32775, dtype=np.float32)
    with pytest.raises(ValueError, match="32768"):
        lead_vw_pip_select(
            long_flat,
            np.array([0], dtype=np.int64),
            np.array([32768], dtype=np.int64),
            np.array([1000], dtype=np.int64),
            300,
            20,
            3,
            True,
            True,
            1,
            256,
        )
    with pytest.raises(ValueError, match="32768"):
        build_nvg_time_int_batch(
            np.arange(32769, dtype=np.uint16),
            np.zeros(32769, dtype=np.int16),
            np.array([0, 32769], dtype=np.int64),
        )

    h5_a = tmp_path / "fp_a.h5"
    _write_compact_h5(h5_a, [sample_nan], cfg, tmp_path / "blk_a")
    arr_a = GraphIndexArrays.from_hdf5(h5_a, beat_timing=True)
    ds_a = ExamGraphDataset(h5_a, [0], num_leads=12, arrays=arr_a, beat_timing=True)
    from training.compact_dataset import check_compact_kernel_bounds, validate_compact_nodes

    with pytest.raises(ValueError, match="does not match"):
        validate_compact_nodes(
            np.array([0], dtype=np.uint16),
            np.array([0, 20], dtype=np.int64),
            np.array([300], dtype=np.int64),
        )
    with pytest.raises(ValueError, match="disagree with node slice length"):
        check_compact_kernel_bounds(
            np.array([0], dtype=np.uint16),
            np.array([0], dtype=np.int16),
            np.array([0, 20], dtype=np.int64),
            np.array([300], dtype=np.int64),
        )
    ds_a.close()

    cfg_b = _compact_v2_config(quant_scale=128, post_r_fraction=0.35)
    assert derive_dataset_filename(cfg) != derive_dataset_filename(cfg_b)
    h5_b = tmp_path / "fp_b.h5"
    _write_compact_h5(h5_b, [sample_nan], cfg_b, tmp_path / "blk_b")
    meta_a = read_hdf5_meta(h5_a)
    meta_b = read_hdf5_meta(h5_b)
    assert meta_a.fingerprint != meta_b.fingerprint
    with pytest.raises(ValueError, match="compact_v2_spec"):
        assert_test_meta_compatible(meta_a, meta_b)

    sentinel = np.full((2, 3), 999, dtype=np.int16)
    view_1 = sentinel[:, :1]
    with pytest.raises(ValueError, match="capacity overflow"):
        nvg_time_int_fill_local_batch(
            np.array([0, 1, 2], dtype=np.uint16),
            np.array([0, -2, 0], dtype=np.int16),
            np.array([0, 3], dtype=np.int64),
            np.array([0, 1], dtype=np.int64),
            view_1,
        )
    assert np.all(sentinel[:, 1:] == 999)

    fs = 300
    dur = 10.0
    t = np.arange(round(fs * dur), dtype=np.float64) / float(fs)
    rr = 60.0 / 45.0
    r_times = np.arange(0.6, dur - 0.5, rr)
    for t_amp in (0.55, 0.80, 1.00):
        sb_wave = np.zeros_like(t)
        for rt in r_times:
            sb_wave += 0.15 * np.exp(-0.5 * ((t - (rt - 0.16)) / 0.025) ** 2)
            sb_wave += 1.20 * np.exp(-0.5 * ((t - rt) / 0.012) ** 2)
            sb_wave -= 0.30 * np.exp(-0.5 * ((t - (rt + 0.025)) / 0.010) ** 2)
            sb_wave += t_amp * np.exp(-0.5 * ((t - (rt + 0.38)) / 0.060) ** 2)
        sb_sig = np.tile(sb_wave.astype(np.float32), (12, 1))
        sb_res = detect_global_vcg_peaks(sb_sig, list(range(12)), sampling_rate=fs)
        assert hasattr(sb_res, "peaks")
        assert sb_res.peaks.size == r_times.size
        assert 40.0 <= sb_res.median_hr_bpm <= 50.0
        sb_sample = ExamSample(
            exam_id=f"ex_sb_{round(t_amp * 100)}",
            patient_id="p_sb",
            strat_fold=1,
            labels=np.array([0, 0, 0, 1, 0, 0], dtype=np.uint8),
            label_names=label_names,
            label_taxonomy="code6",
            signal=sb_sig,
            sampling_rate=fs,
        )
        sb_exam = process_exam(sb_sample, cfg)
        assert sb_exam.success and sb_exam.compact is not None
        assert sb_exam.compact.beat_rpeak.size == r_times.size

    sig_300 = _synthetic_ecg(n_leads=12, fs=300, duration_sec=8.0, hr_bpm=75.0, seed=31)
    sig_500 = _synthetic_ecg(n_leads=12, fs=500, duration_sec=8.0, hr_bpm=75.0, seed=32)
    s300 = ExamSample(
        exam_id="ex_300",
        patient_id="p_300",
        strat_fold=1,
        labels=np.zeros(6, dtype=np.uint8),
        label_names=label_names,
        label_taxonomy="code6",
        signal=sig_300,
        sampling_rate=300,
    )
    s500 = ExamSample(
        exam_id="ex_500",
        patient_id="p_500",
        strat_fold=1,
        labels=np.zeros(6, dtype=np.uint8),
        label_names=label_names,
        label_taxonomy="code6",
        signal=sig_500,
        sampling_rate=500,
    )
    h5_mix = tmp_path / "mixed_rates.h5"
    _write_compact_h5(h5_mix, [s300, s500], cfg, tmp_path / "blk_mix")
    arr_mix = GraphIndexArrays.from_hdf5(h5_mix, beat_timing=False)
    ds_mix = ExamGraphDataset(h5_mix, [0, 1], num_leads=12, arrays=arr_mix)
    mix_stats = graph_reduction_stats(ds_mix)
    assert mix_stats["source_sampling_rate_hz"] == [300, 500]
    assert "mixed-rate (300/500 Hz)" in mix_stats["retained_fraction_native"]["label"]
    with h5py.File(h5_mix, "r") as f_mix:
        e_bptr = f_mix["exam_beat_ptr"][:]
        e_lmask = f_mix["exam_lead_mask"][:]
        e_sr = f_mix["exam_source_sampling_rate"][:]
        b_start = f_mix["beat_start"][:]
        b_end = f_mix["beat_end"][:]
        g_nn = f_mix["graph_n_nodes"][:]
        expected_ret: list[float] = []
        g_pos = 0
        for ei in range(2):
            n_active = int(popcount_u16(e_lmask[ei : ei + 1])[0])
            b0, b1 = int(e_bptr[ei]), int(e_bptr[ei + 1])
            spans = (b_end[b0:b1].astype(np.float64) - b_start[b0:b1].astype(np.float64)) + 1.0
            for span in np.repeat(spans, n_active):
                expected_ret.append(float(g_nn[g_pos]) / (span * float(e_sr[ei]) / 300.0))
                g_pos += 1
        assert np.isclose(
            mix_stats["retained_fraction_native"]["mean"],
            float(np.mean(expected_ret)),
            rtol=1e-6,
            atol=1e-9,
        )
    eff_script = REPO_ROOT / "scripts" / "evaluation" / "efficiency_eval.py"
    spec = importlib.util.spec_from_file_location("efficiency_eval_mod", eff_script)
    assert spec is not None and spec.loader is not None
    eff_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(eff_mod)
    assert eff_mod._format_source_sr(300) == "300 Hz"
    assert eff_mod._format_source_sr([300, 500]) == "mixed-rate (300/500 Hz)"
    rendered = "\n".join(eff_mod._format_graph_reduction_section(mix_stats))
    assert "mixed-rate (300/500 Hz)" in rendered
    ds_mix.close()

    p_wave = np.zeros_like(t)
    for rt in r_times:
        p_wave += 0.15 * np.exp(-0.5 * ((t - (rt - 0.40)) / 0.025) ** 2)
        p_wave += 1.20 * np.exp(-0.5 * ((t - rt) / 0.012) ** 2)
        p_wave -= 0.30 * np.exp(-0.5 * ((t - (rt + 0.025)) / 0.010) ** 2)
        p_wave += 0.30 * np.exp(-0.5 * ((t - (rt + 0.38)) / 0.060) ** 2)
    p_sig = np.tile(p_wave.astype(np.float32), (12, 1))
    p_res = detect_global_vcg_peaks(p_sig, list(range(12)), sampling_rate=fs)
    assert hasattr(p_res, "peaks")
    assert p_res.peaks.size == r_times.size
    assert 40.0 <= p_res.median_hr_bpm <= 50.0
    p_sample = ExamSample(
        exam_id="ex_sb_pwave",
        patient_id="p_sb_p",
        strat_fold=1,
        labels=np.array([0, 0, 0, 1, 0, 0], dtype=np.uint8),
        label_names=label_names,
        label_taxonomy="code6",
        signal=p_sig,
        sampling_rate=fs,
    )
    p_exam = process_exam(p_sample, cfg)
    assert p_exam.success and p_exam.compact is not None
    assert p_exam.compact.beat_rpeak.size == r_times.size

    art_t = np.arange(round(fs * 10.0), dtype=np.float64) / float(fs)
    clean_wave = np.zeros_like(art_t)
    clean_r = np.arange(0.7, 9.2, 0.75)
    for rt in clean_r:
        clean_wave += 1.0 * np.exp(-0.5 * ((art_t - rt) / 0.012) ** 2)
    art_sig = np.tile(clean_wave.astype(np.float32), (12, 1))
    rng_art = np.random.default_rng(77)
    spike_idx = np.arange(150, art_t.size - 150, 90)
    for idx_s in spike_idx:
        art_sig[11, idx_s - 2 : idx_s + 3] += rng_art.choice([-1.0, 1.0]) * np.array(
            [2.0, 4.5, 7.0, 4.5, 2.0], dtype=np.float32
        )
    art_stds = np.std(art_sig.astype(np.float64), axis=1)
    assert art_stds[11] < 8.0 * float(np.median(art_stds))
    art_res = detect_global_vcg_peaks(art_sig, list(range(12)), sampling_rate=fs)
    assert hasattr(art_res, "peaks")
    assert art_res.peaks.size == clean_r.size
    for rt in clean_r:
        expected_sample = round(rt * fs)
        assert int(np.min(np.abs(art_res.peaks - expected_sample))) <= 15

    flat_sig = np.full((12, art_t.size), 0.0, dtype=np.float32)
    rng_flat = np.random.default_rng(91)
    for li in range(12):
        flat_sig[li] = (0.002 * rng_flat.standard_normal(art_t.size)).astype(np.float32)
    for li in (1, 2, 3, 4, 5, 11):
        flat_sig[li] += clean_wave.astype(np.float32)
    flat_res = detect_global_vcg_peaks(flat_sig, list(range(12)), sampling_rate=fs)
    assert hasattr(flat_res, "peaks")
    assert flat_res.peaks.size == clean_r.size
    for rt in clean_r:
        assert int(np.min(np.abs(flat_res.peaks - round(rt * fs)))) <= 15

    big_wave = np.zeros_like(art_t)
    big_times = [0.6, 1.35, 2.4, 3.15, 4.2, 4.95, 6.0, 6.75]
    for bi, bt in enumerate(big_times):
        if bi % 2 == 0:
            big_wave += 4.5 * np.exp(-0.5 * ((art_t - bt) / 0.018) ** 2)
        else:
            big_wave += 1.1 * np.exp(-0.5 * ((art_t - bt) / 0.018) ** 2)
    big_sig = np.tile(big_wave.astype(np.float32), (12, 1))
    big_res = detect_global_vcg_peaks(big_sig, list(range(12)), sampling_rate=fs)
    assert hasattr(big_res, "peaks")
    assert big_res.peaks.size == len(big_times)
    for bt in big_times:
        assert int(np.min(np.abs(big_res.peaks - round(bt * fs)))) <= 15

    burst_wave = np.zeros_like(art_t)
    for st in (0.5, 1.0, 1.5, 2.0, 2.5):
        burst_wave += 4.2 * np.exp(-0.5 * ((art_t - st) / 0.012) ** 2)
    clean_tail = np.arange(3.4, 9.5, 0.85)
    for rt in clean_tail:
        burst_wave += 1.0 * np.exp(-0.5 * ((art_t - rt) / 0.012) ** 2)
    burst_sig = np.tile(burst_wave.astype(np.float32), (12, 1))
    burst_res = detect_global_vcg_peaks(burst_sig, list(range(12)), sampling_rate=fs)
    assert hasattr(burst_res, "peaks")
    for rt in clean_tail:
        assert int(np.min(np.abs(burst_res.peaks - round(rt * fs)))) <= 15

    lead_t_wave = np.zeros_like(t)
    lead_t_wave += 0.40 * np.exp(-0.5 * ((t - 0.18) / 0.060) ** 2)
    r_shifted = np.arange(rr - 0.20, dur - 0.3, rr)
    for rt in r_shifted:
        lead_t_wave += 0.15 * np.exp(-0.5 * ((t - (rt - 0.16)) / 0.025) ** 2)
        lead_t_wave += 1.20 * np.exp(-0.5 * ((t - rt) / 0.012) ** 2)
        lead_t_wave -= 0.30 * np.exp(-0.5 * ((t - (rt + 0.025)) / 0.010) ** 2)
        lead_t_wave += 0.40 * np.exp(-0.5 * ((t - (rt + 0.38)) / 0.060) ** 2)
    lead_t_sig = np.tile(lead_t_wave.astype(np.float32), (12, 1))
    lead_t_res = detect_global_vcg_peaks(lead_t_sig, list(range(12)), sampling_rate=fs)
    assert hasattr(lead_t_res, "peaks")
    assert lead_t_res.peaks.size == r_shifted.size
    lead_t_sample = ExamSample(
        exam_id="ex_leading_t",
        patient_id="p_lt",
        strat_fold=1,
        labels=np.array([0, 0, 0, 1, 0, 0], dtype=np.uint8),
        label_names=label_names,
        label_taxonomy="code6",
        signal=lead_t_sig,
        sampling_rate=fs,
    )
    lead_t_exam = process_exam(lead_t_sample, cfg)
    assert lead_t_exam.success and lead_t_exam.compact is not None
    assert lead_t_exam.compact.beat_rpeak.size == r_shifted.size


def test_dual_nvg_exact_parity_and_prot5_anchors(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)
    for _ in range(50):
        k = int(rng.integers(3, 35))
        t_u16 = np.sort(rng.choice(400, size=k, replace=False)).astype(np.uint16)
        y_i16 = rng.integers(-30000, 30000, size=k, dtype=np.int16)
        ptr = np.array([0, k], dtype=np.int64)
        e_dual, c_dual = build_dual_nvg_time_int_batch(t_u16, y_i16, ptr)
        e_up, _ = build_nvg_time_int_batch(t_u16, y_i16, ptr)
        e_lo, _ = build_nvg_time_int_batch(t_u16, (-y_i16).astype(np.int16), ptr)
        expected = sorted(
            {(int(e_up[0, j]), int(e_up[1, j])) for j in range(e_up.shape[1])}
            | {(int(e_lo[0, j]), int(e_lo[1, j])) for j in range(e_lo.shape[1])}
        )
        got = [(int(e_dual[0, j]), int(e_dual[1, j])) for j in range(e_dual.shape[1])]
        assert got == expected
        assert int(c_dual[0]) == len(expected)

    label_names = ("1dAVb", "RBBB", "LBBB", "SB", "AF", "ST")
    samples = [
        ExamSample(
            exam_id=f"dual_{i}",
            patient_id=f"p_dual_{i}",
            strat_fold=1,
            labels=np.array([i % 2, 0, 1, 0, 0, 0], dtype=np.uint8),
            label_names=label_names,
            label_taxonomy="code6",
            signal=_synthetic_ecg(
                n_leads=12, fs=300, duration_sec=8.0, hr_bpm=70.0 + 5 * i, seed=50 + i
            ),
            sampling_rate=300,
        )
        for i in range(2)
    ]
    cfg = _compact_v2_config(post_r_fraction=0.50)
    h5_path = tmp_path / "dual_nvg.h5"
    _write_compact_h5(h5_path, samples, cfg, tmp_path / "blk_dual")
    arr = GraphIndexArrays.from_hdf5(h5_path, beat_timing=True)
    rep_dual = SubgraphRepresentationConfig(adjacency="dual_visibility", edge_attributes="derived")
    ds_dual = ExamGraphDataset(
        h5_path,
        [0, 1],
        num_leads=12,
        arrays=arr,
        beat_timing=True,
        subgraph_representation=rep_dual,
    )
    assert ds_dual.packed
    packed = ds_dual.__getitems__([0, 1])
    assert not isinstance(packed, list)
    hb = packed.to("cpu")
    pyg_batch = Batch.from_data_list([ds_dual[0], ds_dual[1]])
    assert torch.equal(hb.edge_index, pyg_batch.edge_index)
    assert torch.equal(hb.edge_attr, pyg_batch.edge_attr)
    assert torch.equal(hb.x, pyg_batch.x)
    ds_up = ExamGraphDataset(h5_path, [0, 1], num_leads=12, arrays=arr, beat_timing=True)
    hb_up = ds_up.__getitems__([0, 1]).to("cpu")  # type: ignore[union-attr]
    assert hb.edge_index.shape[1] > hb_up.edge_index.shape[1]
    model = LynxECGModel(
        num_classes=6,
        num_leads=12,
        hidden_channels=32,
        in_channels=2,
        edge_dim=2,
        beat_encoder="gine",
        beat_encoder_layers=2,
        beat_encoder_mlp_hidden=64,
        node_rpeak_time=True,
        phase1_readout="regional",
    )
    out = model(
        hb.x,
        hb.edge_index,
        hb.edge_attr,
        hb.subgraph_node_batch,
        hb.super_edge_index,
        hb.super_edge_step,
        hb.subgraph_lead,
        hb.subgraph_exam,
        batch_size=hb.num_graphs,
        subgraph_beat=hb.subgraph_beat,
        node_rpeak_t=hb.node_rpeak_t,
        beat_feat=hb.beat_feat,
        beat_rpeak_t=hb.beat_rpeak_t,
        max_lead_beats=hb.max_lead_beats,
    )
    logits = out.logits
    assert logits.shape == (2, 6) and torch.isfinite(logits).all()
    ds_dual.close()
    ds_up.close()

    fs = 300
    n_seg = int(1.0 * fs)
    r_loc = int(0.45 * fs)
    tt = (np.arange(n_seg, dtype=np.float64) - r_loc) / float(fs)
    seg = (
        0.18 * np.exp(-0.5 * ((tt + 0.34) / 0.025) ** 2)
        - 0.45 * np.exp(-0.5 * ((tt + 0.055) / 0.015) ** 2)
        + 1.30 * np.exp(-0.5 * (tt / 0.018) ** 2)
        - 0.50 * np.exp(-0.5 * ((tt - 0.075) / 0.018) ** 2)
        + 0.35 * np.exp(-0.5 * ((tt - 0.26) / 0.055) ** 2)
    )
    anc = prot5_anchors(seg, r_loc, fs, True)
    p_ms = (int(anc[3]) - r_loc) * 1000.0 / fs
    t_ms = (int(anc[4]) - r_loc) * 1000.0 / fs
    assert -355.0 <= p_ms <= -325.0, f"expected P anchor near -340 ms, got {p_ms:.1f} ms"
    assert 245.0 <= t_ms <= 275.0, f"expected T anchor near +260 ms, got {t_ms:.1f} ms"
