"""Standalone builder for stored-edge ablation graph HDF5s (turning_points, uniform, all_points)."""

from __future__ import annotations

import argparse
import functools
import json
import sys
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any, Literal

import h5py
import numpy as np
from numba import njit
from scipy.signal import butter

from lynx_ecg.config.dataset import QCConfig
from lynx_ecg.data.exam import segment_exam
from lynx_ecg.data.filtering import sosfiltfilt_padlen, sosfiltfilt_rows
from lynx_ecg.data.labels import validate_labels
from lynx_ecg.data.records import ExamResult
from lynx_ecg.data.reduction import MAX_GRAPH_NODES
from lynx_ecg.data.schema import VLEN_STR
from lynx_ecg.data.sources import ExamSample, get_loader, iter_samples
from lynx_ecg.data.variants import get_source_variant
from lynx_ecg.files import staged_artifact

AblationMethod = Literal["turning_points", "uniform", "all_points"]
_GRAPH_LEADS, _BANDPASS, _TP_LOWPASS_HZ, _QC = tuple(range(12)), (0.5, 40.0, 4), 40.0, QCConfig()

# (name, initial_shape, dtype, chunks, compress)
_SPECS: tuple[tuple[str, tuple[int, ...], Any, tuple[int, ...] | None, bool], ...] = (
    ("exam_id", (0,), VLEN_STR, None, False),
    ("exam_graph_ptr", (1,), np.int64, None, False),
    ("graph_lead", (0,), np.int16, None, True),
    ("graph_r_peak_sample", (0,), np.uint32, None, True),
    ("graph_start_sample", (0,), np.uint32, None, True),
    ("graph_end_sample", (0,), np.uint32, None, True),
    ("graph_node_ptr", (1,), np.int64, None, False),
    ("graph_edge_ptr", (1,), np.int64, None, False),
    ("node_x", (0, 2), np.float32, (65536, 2), True),
    ("edge_index", (0, 2), np.int16, (131072, 2), True),
)


@functools.lru_cache(maxsize=8)
def _tp_lowpass_sos(fs: int) -> np.ndarray:
    return np.asarray(butter(4, _TP_LOWPASS_HZ, "lowpass", fs=fs, output="sos"), np.float64)


@njit(cache=True)
def turning_points_indices(y: np.ndarray, r_loc: int, max_gap: int) -> np.ndarray:
    """Sorted local indices of local extrema + R-peak + endpoints + max-gap fill."""
    n = y.size
    sel = np.zeros(max(n, 1), np.bool_)
    last = 0.0
    for k in range(n - 1):
        d = y[k + 1] - y[k]
        if d != 0.0:
            s = 1.0 if d > 0.0 else -1.0
            if last != 0.0 and s != last:
                sel[k] = True
            last = s
    if 0 <= r_loc < n:
        sel[r_loc] = True
    if n > 0:
        if int(np.sum(sel[:n])) < 2:
            sel[int(np.argmax(y))] = sel[int(np.argmin(y))] = True
        sel[0] = sel[n - 1] = True
    if n >= 3 and max_gap > 0:
        base = np.flatnonzero(sel[:n])
        for k in range(base.size - 1):
            lo, gap = base[k], base[k + 1] - base[k]
            if gap > max_gap:
                n_ins = (gap - 1) // max_gap
                step = gap / (n_ins + 1)
                for j in range(1, n_ins + 1):
                    sel[int(np.rint(lo + j * step))] = True
    return np.flatnonzero(sel[:n]).astype(np.int64)


@njit(cache=True)
def visibility_edges_forward(y: np.ndarray) -> np.ndarray:
    """Forward Natural Visibility Graph edges ``int16 [E, 2]`` with ``src < dst``."""
    n = y.size
    if n <= 1:
        return np.empty((0, 2), np.int16)
    edges, pos = np.empty((n * (n - 1) // 2, 2), np.int16), 0
    for i in range(n - 1):
        yi, best = y[i], y[i + 1] - y[i]
        edges[pos, 0], edges[pos, 1] = np.int16(i), np.int16(i + 1)
        pos += 1
        for j in range(i + 2, n):
            slope = (y[j] - yi) / float(j - i)
            if slope > best:
                edges[pos, 0], edges[pos, 1] = np.int16(i), np.int16(j)
                pos += 1
                best = slope
    return edges[:pos].copy()


def _exam_beats_and_nodes(
    sample: ExamSample,
    method: AblationMethod,
    resample_to_hz: int | None,
    post_r_fraction: float,
    uniform_k: int,
    max_gap_ms: float,
) -> tuple[int, list[tuple[int, int, int, int]], list[np.ndarray], list[np.ndarray]] | None:
    try:
        seg_out = segment_exam(
            sample.signal,
            sample.sampling_rate,
            exam_id=sample.exam_id,
            graph_leads=_GRAPH_LEADS,
            qc=_QC,
            post_r_fraction=post_r_fraction,
            signal_filter=_BANDPASS,
            resample_to_hz=resample_to_hz,
            normalize=True,
        )
    except ValueError:
        return None
    if isinstance(seg_out, ExamResult):
        return None
    sig, finite, fs = seg_out.signal, seg_out.lead_finite, seg_out.sampling_rate
    lp_sig = None
    if method == "turning_points":
        sos = _tp_lowpass_sos(fs)
        if sig.shape[1] <= sosfiltfilt_padlen(sos):
            return None
        lp_sig = sosfiltfilt_rows(sos, sig.astype(np.float64)).astype(np.float32)

    max_gap = max(1, round(max_gap_ms * fs / 1000.0))
    triples = list(
        zip(seg_out.starts.tolist(), seg_out.ends.tolist(), seg_out.peaks.tolist(), strict=True)
    )
    min_amp, min_beats = _QC.beat_min_amplitude, _QC.min_valid_beats_per_lead
    meta, node_xs, edge_parts = [], [], []
    for lead_i in _GRAPH_LEADS:
        if lead_i >= sig.shape[0] or not finite[lead_i]:
            continue
        lsig = sig[lead_i]
        ptps = [float(lsig[s : e + 1].max() - lsig[s : e + 1].min()) for s, e, _ in triples]
        if sum(v > min_amp for v in ptps) < min_beats:
            continue
        llp = None if lp_sig is None else lp_sig[lead_i]
        for (s, e, rp), ptp in zip(triples, ptps, strict=True):
            if ptp <= min_amp:
                continue
            seg = lsig[s : e + 1]
            if method == "all_points" or (method == "uniform" and seg.size <= uniform_k):
                sel = np.arange(seg.size, dtype=np.int64)
            elif method == "uniform":
                grid = np.linspace(0.0, float(seg.size - 1), uniform_k)
                sel = np.unique(np.rint(grid).astype(np.int64))
            else:
                ref = np.ascontiguousarray(seg if llp is None else llp[s : e + 1], np.float64)
                sel = turning_points_indices(ref, rp - s, max_gap)
            if not (2 <= sel.size <= MAX_GRAPH_NODES):
                continue
            y_sel = seg[sel].astype(np.float64)
            t_norm = (sel.astype(np.float64) / max(float(e - s), 1.0)).astype(np.float32)
            meta.append((lead_i, rp, s, e))
            node_xs.append(np.column_stack((y_sel.astype(np.float32), t_norm)))
            edge_parts.append(visibility_edges_forward(y_sel))
    return (fs, meta, node_xs, edge_parts) if meta else None


def _append_exam(
    ds: dict[str, h5py.Dataset], sample: ExamSample, data: tuple, names: tuple[str, ...]
) -> None:
    _, meta, node_xs, edge_parts = data
    if tuple(sample.label_names) != names:
        raise ValueError(f"Exam {sample.exam_id!r} label_names mismatch")
    labels = validate_labels(sample.labels, shape=(len(names),), context=sample.exam_id)
    cols = list(zip(*meta, strict=True))
    n_ptr = ds["node_x"].shape[0] + np.cumsum([x.shape[0] for x in node_xs], dtype=np.int64)
    e_ptr = ds["edge_index"].shape[0] + np.cumsum([e.shape[0] for e in edge_parts], dtype=np.int64)
    g_ptr = np.array([ds["graph_lead"].shape[0] + len(meta)], dtype=np.int64)
    rows = (
        ("exam_id", np.array([sample.exam_id], dtype=object)),
        ("exam_labels", labels[None, :]),
        ("exam_graph_ptr", g_ptr),
        *((spec[0], np.asarray(cols[i], dtype=spec[2])) for i, spec in enumerate(_SPECS[2:6])),
        ("graph_node_ptr", n_ptr),
        ("graph_edge_ptr", e_ptr),
        ("node_x", np.concatenate(node_xs)),
        ("edge_index", np.concatenate(edge_parts)),
    )
    for name, vals in rows:
        if vals.shape[0]:
            old = ds[name].shape[0]
            ds[name].resize((old + vals.shape[0], *ds[name].shape[1:]))
            ds[name][old:] = vals


def build_ablation_dataset(
    samples: Iterable[ExamSample],
    output_path: Path,
    *,
    method: AblationMethod,
    resample_to_hz: int | None = 300,
    post_r_fraction: float = 0.5,
    uniform_k: int = 30,
    max_gap_ms: float = 80.0,
    compression: Literal["lzf", "none"] = "lzf",
    overwrite: bool = False,
) -> dict[str, Any]:
    """Build one stored-edge ablation HDF5 from an ``ExamSample`` stream and return stats."""
    output_path = Path(output_path)
    if output_path.exists() and not overwrite:
        raise FileExistsError(f"Output already exists (pass --overwrite): {output_path}")
    comp = "lzf" if compression == "lzf" else None
    skipped, effective_fs, label_names = 0, None, None

    with staged_artifact(output_path, overwrite=overwrite) as staged, h5py.File(staged, "w") as h5:
        ds: dict[str, h5py.Dataset] = {}
        for name, shape, dt, chunks, use_comp in _SPECS:
            kw: dict[str, Any] = {"maxshape": (None, *shape[1:]), "dtype": dt}
            if chunks is not None:
                kw["chunks"] = chunks
            if use_comp and comp is not None:
                kw["compression"] = comp
            ds[name] = h5.create_dataset(name, shape=shape, **kw)
            if shape[0] == 1:
                ds[name][0] = 0
        for sample in samples:
            data = _exam_beats_and_nodes(
                sample, method, resample_to_hz, post_r_fraction, uniform_k, max_gap_ms
            )
            if data is None:
                skipped += 1
                continue
            if label_names is None:
                effective_fs, label_names = data[0], tuple(sample.label_names)
                w = len(label_names)
                ds["exam_labels"] = h5.create_dataset(
                    "exam_labels", (0, w), np.uint8, maxshape=(None, w)
                )
            _append_exam(ds, sample, data, label_names)
        if effective_fs is None or label_names is None:
            raise RuntimeError("No valid exams were written to the ablation HDF5.")
        n_ex, n_g, n_n, n_e = (
            ds[k].shape[0] for k in ("exam_id", "graph_lead", "node_x", "edge_index")
        )
        h5.attrs.update(
            {
                "storage_format": "stored_edges_ablation",
                "node_reduction_method": method,
                "sampling_rate": effective_fs,
                "post_r_fraction": float(post_r_fraction),
                "uniform_k": uniform_k,
                "max_gap_ms": float(max_gap_ms),
                "exam_label_names": list(label_names),
            }
        )

    size_bytes = output_path.stat().st_size
    return {
        "output": str(output_path),
        "method": method,
        "num_exams": n_ex,
        "skipped_exams": skipped,
        "num_graphs": n_g,
        "num_nodes": n_n,
        "num_edges": n_e,
        "bytes": size_bytes,
        "size_gb": round(size_bytes / 1e9, 4),
    }


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", required=True, choices=("code100", "codetest", "ptbxl", "code15"))
    p.add_argument("--variant", required=True, help="source variant, such as wfdb or 500hz")
    p.add_argument("--method", required=True, choices=("turning_points", "uniform", "all_points"))
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--uniform-k", type=int, default=30, help="nodes per beat of uniform")
    p.add_argument("--max-gap-ms", type=float, default=80.0, help="longest gap of turning_points")
    p.add_argument("--resample-to-hz", type=int, default=300)
    p.add_argument("--post-r-fraction", type=float, default=0.5)
    p.add_argument(
        "--ptbxl-label-mapping", choices=("superclass5", "code6_strict"), default="code6_strict"
    )
    p.add_argument("--limit", type=int, help="build only the first exams")
    p.add_argument("--packed-source", type=Path, help="CODE-100 packed by pack_code100.py")
    p.add_argument("--compression", choices=("lzf", "none"), default="lzf")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--summary-json", type=Path, default=None)
    a = p.parse_args(argv)
    get_source_variant(a.source, a.variant)
    loader = get_loader(
        a.source,
        a.variant,
        limit_exams=a.limit,
        ptbxl_label_mapping=a.ptbxl_label_mapping,
        packed_dir=a.packed_source,
    )
    opts = {
        k: getattr(a, k)
        for k in (
            "method",
            "resample_to_hz",
            "post_r_fraction",
            "uniform_k",
            "max_gap_ms",
            "compression",
            "overwrite",
        )
    }
    text = json.dumps(build_ablation_dataset(iter_samples(loader), a.output, **opts), indent=2)
    print(text)
    if a.summary_json is not None:
        a.summary_json.parent.mkdir(parents=True, exist_ok=True)
        a.summary_json.write_text(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
