"""Standalone builder for stored-edge ablation graph HDF5s (turning_points, uniform, all_points).

Kept outside ``src/`` so the core LYNX v3 pipeline remains strictly ``compact_nodes_v2``.
Reuses ``src/dataset/`` loaders, filtering, resampling, normalization, and 3D-VCG beat alignment,
then constructs forward Natural Visibility Graphs and writes stored-edge HDF5 files for
storage comparisons.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any, Literal

import h5py
import numpy as np
from numba import njit
from scipy.signal import butter

from config.models import QCConfig
from dataset.builder import _stabilize_gapless_beats
from dataset.filtering import (
    apply_bandpass,
    cached_bandpass_sos,
    sosfiltfilt_padlen,
    sosfiltfilt_rows,
)
from dataset.labels import validate_label_vector
from dataset.loaders import ExamSample, get_loader
from dataset.normalization import DegenerateAmplitudeError, p95_lead_median_scale
from dataset.resampling import resample_signal
from dataset.schema import VLEN_STR
from dataset.sources import get_source_variant
from dataset.vcg_rpeaks import GlobalRPeakFailure, detect_global_vcg_peaks
from ecg_artifact_io import staged_artifact

AblationMethod = Literal["turning_points", "uniform", "all_points"]
MAX_GRAPH_NODES = int(np.iinfo(np.int16).max) + 1


@njit(cache=True)
def turning_points_indices(
    y_filt: np.ndarray, r_peak_local_idx: int, max_gap_samples: int
) -> np.ndarray:
    """Sorted local indices of local extrema + R-peak + endpoints + max-gap fill."""
    n = y_filt.size
    selected = np.zeros(max(n, 1), np.bool_)
    if n < 3:
        if n > 0:
            selected[0] = True
            selected[n - 1] = True
            if 0 <= r_peak_local_idx < n:
                selected[r_peak_local_idx] = True
        return np.flatnonzero(selected[:n]).astype(np.int64)

    dy = np.empty(n - 1, np.float64)
    for k in range(n - 1):
        dy[k] = y_filt[k + 1] - y_filt[k]
    for k in range(n - 2):
        if dy[k] * dy[k + 1] < 0:
            selected[k + 1] = True

    dy_sign = np.sign(dy)
    last = 0.0
    seen = False
    for k in range(n - 1):
        if dy_sign[k] != 0:
            last = dy_sign[k]
            seen = True
        elif seen:
            dy_sign[k] = last
    for k in range(n - 2):
        if dy_sign[k] * dy_sign[k + 1] < 0:
            selected[k + 1] = True

    if 0 <= r_peak_local_idx < n:
        selected[r_peak_local_idx] = True

    if int(np.sum(selected[:n])) < 2:
        selected[int(np.argmax(y_filt))] = True
        selected[int(np.argmin(y_filt))] = True
    if int(np.sum(selected[:n])) < 2:
        if not selected[0]:
            selected[0] = True
        else:
            selected[n - 1] = True

    selected[0] = True
    selected[n - 1] = True
    if max_gap_samples > 0:
        base = np.flatnonzero(selected[:n])
        for k in range(base.size - 1):
            lo = base[k]
            gap = base[k + 1] - lo
            if gap > max_gap_samples:
                n_inserts = (gap - 1) // max_gap_samples
                step = gap / (n_inserts + 1)
                for j in range(1, n_inserts + 1):
                    selected[int(np.rint(lo + j * step))] = True

    return np.flatnonzero(selected[:n]).astype(np.int64)


def uniform_indices(n: int, k: int) -> np.ndarray:
    """Keep ``k`` evenly spaced indices across ``0..n-1`` (endpoints preserved)."""
    if k <= 0:
        raise ValueError(f"uniform_k must be > 0, got {k}")
    if n <= k:
        return np.arange(n, dtype=np.int64)
    return np.unique(np.rint(np.linspace(0.0, float(n - 1), k)).astype(np.int64))


def select_beat_indices(
    seg: np.ndarray,
    seg_lp: np.ndarray | None,
    r_loc: int,
    *,
    method: AblationMethod,
    uniform_k: int,
    max_gap_samples: int,
) -> np.ndarray:
    n = int(seg.size)
    if method == "all_points":
        return np.arange(n, dtype=np.int64)
    if method == "uniform":
        return uniform_indices(n, uniform_k)
    if method == "turning_points":
        ref = seg if seg_lp is None else seg_lp
        return turning_points_indices(
            np.ascontiguousarray(ref, dtype=np.float64), r_loc, max_gap_samples
        )
    raise ValueError(f"unsupported ablation method {method!r}")


@njit(cache=True)
def visibility_edges_forward(x_pos: np.ndarray, y_vals: np.ndarray) -> np.ndarray:
    """Forward Natural Visibility Graph edges ``int16 [2, E]`` with ``src < dst``.

    Uses strict ``slope > best`` tie-breaking, matching divide-and-conquer NVG whenever
    consecutive points are not strictly collinear.
    """
    n = y_vals.size
    if n <= 1:
        return np.empty((2, 0), np.int16)

    count = 0
    for i in range(n - 1):
        xi = x_pos[i]
        yi = y_vals[i]
        best = (y_vals[i + 1] - yi) / (x_pos[i + 1] - xi)
        count += 1
        for j in range(i + 2, n):
            slope = (y_vals[j] - yi) / (x_pos[j] - xi)
            if slope > best:
                count += 1
                best = slope

    edges = np.empty((2, count), np.int16)
    pos = 0
    for i in range(n - 1):
        xi = x_pos[i]
        yi = y_vals[i]
        best = (y_vals[i + 1] - yi) / (x_pos[i + 1] - xi)
        edges[0, pos] = np.int16(i)
        edges[1, pos] = np.int16(i + 1)
        pos += 1
        for j in range(i + 2, n):
            slope = (y_vals[j] - yi) / (x_pos[j] - xi)
            if slope > best:
                edges[0, pos] = np.int16(i)
                edges[1, pos] = np.int16(j)
                pos += 1
                best = slope
    return edges


def _prepare_signal(
    sample: ExamSample,
    *,
    resample_to_hz: int | None,
    highpass_hz: float,
    lowpass_hz: float,
    order: int,
    graph_leads: Sequence[int],
) -> tuple[np.ndarray, np.ndarray, int] | None:
    raw = sample.signal
    if raw.ndim != 2:
        return None
    n_leads, _ = raw.shape
    lead_finite = np.all(np.isfinite(raw), axis=1)
    finite_idx = np.flatnonzero(lead_finite)
    if finite_idx.size == 0:
        return None

    fs = int(sample.sampling_rate)
    block = np.ascontiguousarray(raw[finite_idx], dtype=np.float32)
    sos = cached_bandpass_sos(
        sampling_rate=fs, highpass_hz=highpass_hz, lowpass_hz=lowpass_hz, order=order
    )
    if block.shape[1] <= sosfiltfilt_padlen(sos):
        return None
    block = apply_bandpass(block, sos=sos)

    if resample_to_hz is not None and resample_to_hz != fs:
        block = resample_signal(block, fs, resample_to_hz)
        fs = int(resample_to_hz)

    signal = np.zeros((n_leads, int(block.shape[1])), dtype=np.float32)
    signal[finite_idx] = block
    lead_finite = lead_finite & np.all(np.isfinite(signal), axis=1)
    signal[~lead_finite] = 0.0

    finite_cfg = [int(i) for i in graph_leads if 0 <= int(i) < n_leads and bool(lead_finite[i])]
    if not finite_cfg:
        return None
    try:
        scale = p95_lead_median_scale(signal, finite_cfg)
    except DegenerateAmplitudeError:
        return None
    if scale is not None:
        signal[lead_finite] = (signal[lead_finite] / scale).astype(np.float32, copy=False)
        lead_finite = lead_finite & np.all(np.isfinite(signal), axis=1)
        signal[~lead_finite] = 0.0
        if not any(bool(lead_finite[i]) for i in finite_cfg):
            return None
    return signal, lead_finite, fs


def _append_dataset(ds: h5py.Dataset, values: np.ndarray) -> None:
    if values.shape[0] == 0:
        return
    old = ds.shape[0]
    ds.resize((old + values.shape[0], *ds.shape[1:]))
    ds[old:] = values


def build_ablation_dataset(
    samples: Iterable[ExamSample],
    output_path: Path,
    *,
    method: AblationMethod,
    graph_leads: Sequence[int] = tuple(range(12)),
    resample_to_hz: int | None = 300,
    highpass_hz: float = 0.5,
    lowpass_hz: float = 40.0,
    filter_order: int = 4,
    post_r_fraction: float = 0.5,
    uniform_k: int = 30,
    max_gap_ms: float = 80.0,
    tp_lowpass_hz: float = 40.0,
    compression: Literal["lzf", "none"] = "lzf",
    overwrite: bool = False,
) -> dict[str, Any]:
    """Build one stored-edge ablation HDF5 from an ``ExamSample`` stream and return stats."""
    output_path = Path(output_path)
    if output_path.exists() and not overwrite:
        raise FileExistsError(f"Output already exists (pass --overwrite): {output_path}")
    if method == "turning_points":
        if not (np.isfinite(tp_lowpass_hz) and tp_lowpass_hz > 0.0):
            raise ValueError(f"tp_lowpass_hz must be finite and positive, got {tp_lowpass_hz}")
        if resample_to_hz is not None and not tp_lowpass_hz < resample_to_hz / 2.0:
            nyquist = resample_to_hz / 2.0
            raise ValueError(
                f"tp_lowpass_hz={tp_lowpass_hz} must satisfy 0 < tp_lowpass_hz < {nyquist} "
                f"for resample_to_hz={resample_to_hz}"
            )
    comp = "lzf" if compression == "lzf" else None
    qc = QCConfig()
    min_amp = float(qc.beat_min_amplitude)
    min_valid_beats = int(qc.min_valid_beats_per_lead)
    min_valid_leads = int(qc.min_valid_leads_per_exam)

    lp_sos_cache: dict[int, np.ndarray] = {}
    num_exams = 0
    num_graphs = 0
    num_nodes = 0
    num_edges = 0
    skipped = 0
    effective_fs: int | None = None
    label_names: tuple[str, ...] | None = None

    with staged_artifact(output_path, overwrite=overwrite) as staged, h5py.File(staged, "w") as h5:
        ds_exam_id = h5.create_dataset("exam_id", shape=(0,), maxshape=(None,), dtype=VLEN_STR)
        ds_exam_labels: h5py.Dataset | None = None
        ds_exam_graph_ptr = h5.create_dataset(
            "exam_graph_ptr", shape=(1,), maxshape=(None,), dtype=np.int64
        )
        ds_exam_graph_ptr[0] = 0

        ds_graph_lead = h5.create_dataset(
            "graph_lead", shape=(0,), maxshape=(None,), dtype=np.int16, compression=comp
        )
        ds_graph_rpeak = h5.create_dataset(
            "graph_r_peak_sample", shape=(0,), maxshape=(None,), dtype=np.uint32, compression=comp
        )
        ds_graph_start = h5.create_dataset(
            "graph_start_sample", shape=(0,), maxshape=(None,), dtype=np.uint32, compression=comp
        )
        ds_graph_end = h5.create_dataset(
            "graph_end_sample", shape=(0,), maxshape=(None,), dtype=np.uint32, compression=comp
        )
        ds_graph_node_ptr = h5.create_dataset(
            "graph_node_ptr", shape=(1,), maxshape=(None,), dtype=np.int64
        )
        ds_graph_node_ptr[0] = 0
        ds_graph_edge_ptr = h5.create_dataset(
            "graph_edge_ptr", shape=(1,), maxshape=(None,), dtype=np.int64
        )
        ds_graph_edge_ptr[0] = 0

        ds_node_x = h5.create_dataset(
            "node_x",
            shape=(0, 2),
            maxshape=(None, 2),
            chunks=(65536, 2),
            dtype=np.float32,
            compression=comp,
        )
        ds_edge_index = h5.create_dataset(
            "edge_index",
            shape=(0, 2),
            maxshape=(None, 2),
            chunks=(131072, 2),
            dtype=np.int16,
            compression=comp,
        )

        for sample in samples:
            prepared = _prepare_signal(
                sample,
                resample_to_hz=resample_to_hz,
                highpass_hz=highpass_hz,
                lowpass_hz=lowpass_hz,
                order=filter_order,
                graph_leads=graph_leads,
            )
            if prepared is None:
                skipped += 1
                continue
            signal, lead_finite, fs = prepared
            n_leads, n_samples = signal.shape

            rpeak_res = detect_global_vcg_peaks(
                signal,
                graph_leads,
                sampling_rate=fs,
                min_count=int(qc.rpeak_min_count),
                hr_range_bpm=tuple(qc.rpeak_hr_range_bpm),
                valid_lead_mask=lead_finite,
            )
            if isinstance(rpeak_res, GlobalRPeakFailure):
                skipped += 1
                continue

            kept_starts, kept_ends, kept_peaks, _ = _stabilize_gapless_beats(
                rpeak_res.peaks,
                n_samples=n_samples,
                fs=fs,
                post_r_fraction=float(post_r_fraction),
                min_rr=float(qc.beat_rr_range_seconds[0]),
                max_rr=float(qc.beat_rr_range_seconds[1]),
                min_samples=int(qc.min_samples_per_beat),
                skip_boundary_dur=bool(qc.skip_duration_check_for_boundary_beats),
                min_valid_beats=min_valid_beats,
                exam_id=sample.exam_id,
            )
            if kept_peaks.size < min_valid_beats:
                skipped += 1
                continue

            lp_signal: np.ndarray | None = None
            if method == "turning_points":
                if fs not in lp_sos_cache:
                    if not tp_lowpass_hz < fs / 2.0:
                        raise ValueError(
                            f"tp_lowpass_hz={tp_lowpass_hz} must be below Nyquist ({fs / 2.0} Hz) "
                            f"for exam sampling rate {fs} Hz"
                        )
                    lp_sos_cache[fs] = np.asarray(
                        butter(4, tp_lowpass_hz, btype="lowpass", fs=fs, output="sos"),
                        dtype=np.float64,
                    )
                lp_sos = lp_sos_cache[fs]
                if n_samples <= sosfiltfilt_padlen(lp_sos):
                    skipped += 1
                    continue
                lp_signal = sosfiltfilt_rows(lp_sos, signal.astype(np.float64)).astype(np.float32)

            max_gap_samples = max(1, round(max_gap_ms * fs / 1000.0))
            exam_leads: list[int] = []
            exam_rpeaks: list[int] = []
            exam_starts: list[int] = []
            exam_ends: list[int] = []
            exam_node_x: list[np.ndarray] = []
            exam_edges: list[np.ndarray] = []
            exam_node_counts: list[int] = []
            exam_edge_counts: list[int] = []
            valid_leads = 0

            for lead_idx in graph_leads:
                if lead_idx < 0 or lead_idx >= n_leads or not bool(lead_finite[lead_idx]):
                    continue
                lead_sig = signal[lead_idx]
                non_flat_beats = sum(
                    1
                    for s_i, e_i in zip(kept_starts.tolist(), kept_ends.tolist(), strict=True)
                    if float(lead_sig[s_i : e_i + 1].max() - lead_sig[s_i : e_i + 1].min())
                    > min_amp
                )
                if non_flat_beats < min_valid_beats:
                    continue
                lead_lp = None if lp_signal is None else lp_signal[lead_idx]
                lead_added = 0
                for s, e, rp in zip(
                    kept_starts.tolist(), kept_ends.tolist(), kept_peaks.tolist(), strict=True
                ):
                    seg = lead_sig[s : e + 1]
                    if float(seg.max() - seg.min()) <= min_amp:
                        continue
                    seg_lp = None if lead_lp is None else lead_lp[s : e + 1]
                    sel = select_beat_indices(
                        seg,
                        seg_lp,
                        rp - s,
                        method=method,
                        uniform_k=uniform_k,
                        max_gap_samples=max_gap_samples,
                    )
                    if sel.size < 2 or sel.size > MAX_GRAPH_NODES:
                        continue
                    y_sel = seg[sel].astype(np.float64)
                    span = max(float(e - s), 1.0)
                    t_norm = (sel.astype(np.float64) / span).astype(np.float32)
                    x_pos = np.arange(sel.size, dtype=np.float64)
                    edges = visibility_edges_forward(x_pos, y_sel)

                    exam_leads.append(int(lead_idx))
                    exam_rpeaks.append(int(rp))
                    exam_starts.append(int(s))
                    exam_ends.append(int(e))
                    exam_node_x.append(np.column_stack((y_sel.astype(np.float32), t_norm)))
                    exam_edges.append(edges.T)
                    exam_node_counts.append(int(sel.size))
                    exam_edge_counts.append(int(edges.shape[1]))
                    lead_added += 1
                if lead_added > 0:
                    valid_leads += 1

            if valid_leads < min_valid_leads or not exam_leads:
                skipped += 1
                continue

            cur_label_names = tuple(sample.label_names)
            if ds_exam_labels is None:
                n_cls = len(cur_label_names)
                label_names = cur_label_names
                ds_exam_labels = h5.create_dataset(
                    "exam_labels", shape=(0, n_cls), maxshape=(None, n_cls), dtype=np.uint8
                )
                effective_fs = fs
            elif cur_label_names != label_names:
                raise ValueError(
                    f"Exam {sample.exam_id!r} label_names {cur_label_names!r} != {label_names!r}"
                )

            labels_u8 = validate_label_vector(
                sample.labels,
                num_classes=len(label_names),
                context=f"exam {sample.exam_id!r} labels",
            )
            _append_dataset(ds_exam_id, np.array([sample.exam_id], dtype=object))
            _append_dataset(ds_exam_labels, labels_u8[None, :])
            num_exams += 1

            g_added = len(exam_leads)
            num_graphs += g_added
            _append_dataset(ds_exam_graph_ptr, np.array([num_graphs], dtype=np.int64))
            _append_dataset(ds_graph_lead, np.asarray(exam_leads, dtype=np.int16))
            _append_dataset(ds_graph_rpeak, np.asarray(exam_rpeaks, dtype=np.uint32))
            _append_dataset(ds_graph_start, np.asarray(exam_starts, dtype=np.uint32))
            _append_dataset(ds_graph_end, np.asarray(exam_ends, dtype=np.uint32))

            node_ptrs = num_nodes + np.cumsum(exam_node_counts, dtype=np.int64)
            edge_ptrs = num_edges + np.cumsum(exam_edge_counts, dtype=np.int64)
            num_nodes = int(node_ptrs[-1])
            num_edges = int(edge_ptrs[-1])
            _append_dataset(ds_graph_node_ptr, node_ptrs)
            _append_dataset(ds_graph_edge_ptr, edge_ptrs)
            _append_dataset(ds_node_x, np.concatenate(exam_node_x, axis=0))
            _append_dataset(ds_edge_index, np.concatenate(exam_edges, axis=0))

        if num_exams == 0 or effective_fs is None or label_names is None:
            raise RuntimeError("No valid exams were written to the ablation HDF5.")

        h5.attrs["storage_format"] = "stored_edges_ablation"
        h5.attrs["node_reduction_method"] = method
        h5.attrs["sampling_rate"] = int(effective_fs)
        h5.attrs["post_r_fraction"] = float(post_r_fraction)
        h5.attrs["uniform_k"] = int(uniform_k)
        h5.attrs["max_gap_ms"] = float(max_gap_ms)
        h5.attrs["exam_label_names"] = list(label_names)

    size_bytes = output_path.stat().st_size
    return {
        "output": str(output_path),
        "method": method,
        "num_exams": num_exams,
        "skipped_exams": skipped,
        "num_graphs": num_graphs,
        "num_nodes": num_nodes,
        "num_edges": num_edges,
        "bytes": size_bytes,
        "size_gb": round(size_bytes / 1e9, 4),
    }


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Build standalone stored-edge ablation graph HDF5s "
            "(turning_points, uniform, or all_points) for storage comparisons."
        )
    )
    p.add_argument("--source", required=True, choices=("code100", "codetest", "ptbxl", "code15"))
    p.add_argument("--variant", required=True, help="Source variant (e.g. wfdb, raw_400hz, 500hz).")
    p.add_argument("--method", required=True, choices=("turning_points", "uniform", "all_points"))
    p.add_argument("--output", required=True, type=Path, help="Output HDF5 file path.")
    p.add_argument("--uniform-k", type=int, default=30, help="Target nodes for --method uniform.")
    p.add_argument(
        "--max-gap-ms", type=float, default=80.0, help="Max gap (ms) for --method turning_points."
    )
    p.add_argument("--resample-to-hz", type=int, default=300)
    p.add_argument("--post-r-fraction", type=float, default=0.5)
    p.add_argument(
        "--ptbxl-label-mapping", choices=("superclass5", "code6_strict"), default="code6_strict"
    )
    p.add_argument("--limit", type=int, default=None, help="Optional max exams to process.")
    p.add_argument("--packed-source", type=Path, default=None, help="CODE-100 packed source dir.")
    p.add_argument("--compression", choices=("lzf", "none"), default="lzf")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--summary-json", type=Path, default=None)
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    get_source_variant(args.source, args.variant)
    samples = get_loader(
        args.source,
        args.variant,
        limit_exams=args.limit,
        ptbxl_label_mapping=args.ptbxl_label_mapping,
        packed_dir=args.packed_source,
    )
    summary = build_ablation_dataset(
        samples,
        args.output,
        method=args.method,
        resample_to_hz=args.resample_to_hz,
        post_r_fraction=args.post_r_fraction,
        uniform_k=args.uniform_k,
        max_gap_ms=args.max_gap_ms,
        compression=args.compression,
        overwrite=args.overwrite,
    )
    print(json.dumps(summary, indent=2))
    if args.summary_json is not None:
        args.summary_json.parent.mkdir(parents=True, exist_ok=True)
        args.summary_json.write_text(json.dumps(summary, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
