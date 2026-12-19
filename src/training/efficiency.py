"""Compute-efficiency metrics for LYNX v3 and its compact_nodes_v2 dataset."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

import h5py
import numpy as np
import torch
import torch.nn as nn

from dataset.nvg_int import dual_nvg_time_int_count_batch, nvg_time_int_count_batch
from dataset.schema import popcount_u16
from training.inference import single_exam_inputs

if TYPE_CHECKING:
    from training.dataset import ExamGraphDataset

_FLOPS_COVERAGE_NOTE = (
    "FlopCounterMode convention: get_total_flops() returns FLOPs "
    "(2 ops per multiply-add; MACs = FLOPs / 2). Counts ATen linear ops only; "
    "PyG sparse scatter-gather ops are excluded, so reported FLOPs are a lower bound."
)


def count_parameters(model: nn.Module) -> dict[str, object]:
    submodule_counts = {
        name: sum(p.numel() for p in child.parameters()) for name, child in model.named_children()
    }
    return {"total": sum(p.numel() for p in model.parameters()), "submodules": submodule_counts}


def _summary_stats(arr: np.ndarray) -> dict[str, float]:
    a = np.asarray(arr, dtype=np.float64)
    return {"mean": float(np.mean(a)), "median": float(np.median(a)), "std": float(np.std(a))}


def _beats_to_exam_sums(per_beat: np.ndarray, beats_per_exam: np.ndarray) -> np.ndarray:
    beats_per_exam = np.asarray(beats_per_exam, dtype=np.int64)
    offsets = np.concatenate([[0], np.cumsum(beats_per_exam)])
    result = np.zeros(len(beats_per_exam), dtype=np.float64)
    for i in range(len(beats_per_exam)):
        result[i] = per_beat[int(offsets[i]) : int(offsets[i + 1])].sum()
    return result


def compute_reduction_stats_from_arrays(
    original_num_nodes: np.ndarray,
    reduced_num_nodes: np.ndarray,
    edges_per_beat: np.ndarray,
    beats_per_exam: np.ndarray,
    source_sampling_rate: int | np.ndarray,
    target_sampling_rate: int,
) -> dict[str, object]:
    orig = np.asarray(original_num_nodes, dtype=np.float64)
    reduced = np.asarray(reduced_num_nodes, dtype=np.float64)
    epb = np.asarray(edges_per_beat, dtype=np.float64)
    safe_orig = np.where(orig > 0, orig, 1.0)

    retained_resampled = reduced / safe_orig
    reduction_resampled = 1.0 - retained_resampled

    if isinstance(source_sampling_rate, np.ndarray):
        src_arr = np.asarray(source_sampling_rate, dtype=np.float64)
        if src_arr.ndim != 1:
            raise ValueError(f"source_sampling_rate array must be 1-D, got shape {src_arr.shape}")
        if src_arr.size == len(beats_per_exam):
            src_per_graph = np.repeat(src_arr, beats_per_exam)
        elif src_arr.size == orig.size:
            src_per_graph = src_arr
        else:
            raise ValueError(
                f"source_sampling_rate length {src_arr.size} matches neither "
                f"n_exams ({len(beats_per_exam)}) nor n_graphs ({orig.size})"
            )
        unique_rates = sorted({int(r) for r in np.unique(src_per_graph)})
        source_sr_field: int | list[int] = (
            unique_rates[0] if len(unique_rates) == 1 else unique_rates
        )
        native_label = (
            f"{unique_rates[0]} Hz"
            if len(unique_rates) == 1
            else f"mixed-rate ({'/'.join(str(r) for r in unique_rates)} Hz)"
        )
        implied_orig_native = safe_orig * src_per_graph / target_sampling_rate
    else:
        source_sr_field = int(source_sampling_rate)
        native_label = f"{int(source_sampling_rate)} Hz"
        implied_orig_native = safe_orig * source_sampling_rate / target_sampling_rate

    retained_native = reduced / implied_orig_native
    reduction_native = 1.0 - retained_native
    nodes_per_exam = _beats_to_exam_sums(reduced, beats_per_exam)
    edges_per_exam = _beats_to_exam_sums(epb, beats_per_exam)

    return {
        "n_graphs": len(original_num_nodes),
        "n_exams": len(beats_per_exam),
        "target_sampling_rate_hz": int(target_sampling_rate),
        "source_sampling_rate_hz": source_sr_field,
        "original_nodes_per_beat": _summary_stats(orig),
        "reduced_nodes_per_beat": _summary_stats(reduced),
        "retained_fraction_resampled": {
            **_summary_stats(retained_resampled),
            "label": f"fraction of nodes KEPT (vs {target_sampling_rate} Hz resampled baseline)",
        },
        "reduction_fraction_resampled": {
            **_summary_stats(reduction_resampled),
            "label": f"fraction of nodes REMOVED (vs {target_sampling_rate} Hz resampled baseline)",
        },
        "retained_fraction_native": {
            **_summary_stats(retained_native),
            "label": f"fraction of nodes KEPT (vs implied {native_label} native baseline)",
        },
        "reduction_fraction_native": {
            **_summary_stats(reduction_native),
            "label": f"fraction of nodes REMOVED (vs implied {native_label} native baseline)",
        },
        "edges_per_beat": _summary_stats(epb),
        "nodes_per_exam": _summary_stats(nodes_per_exam),
        "edges_per_exam": _summary_stats(edges_per_exam),
    }


def _positive_int_attr(f: h5py.File, key: str, path: str) -> int:
    if key not in f.attrs:
        raise ValueError(f"{path}: missing required {key} HDF5 attribute")
    try:
        raw = float(f.attrs[key])
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            f"{path}: sampling-rate HDF5 attributes must be positive integers"
        ) from exc
    if not np.isfinite(raw) or raw <= 0 or not raw.is_integer():
        raise ValueError(f"{path}: sampling-rate HDF5 attributes must be positive integers")
    return int(raw)


def graph_reduction_stats(ds: ExamGraphDataset) -> dict[str, object]:
    """Read graph-reduction statistics for the exams in ``ds``."""
    with h5py.File(ds.h5_path, "r") as f:
        target_sr = _positive_int_attr(f, "sampling_rate", ds.h5_path)
        exam_ids = ds.exam_indices
        source_sr: int | np.ndarray
        if "source_sampling_rate" in f.attrs:
            source_sr = _positive_int_attr(f, "source_sampling_rate", ds.h5_path)
        elif "exam_source_sampling_rate" in f:
            ex_rates = np.asarray(f["exam_source_sampling_rate"][:][exam_ids], dtype=np.int64)
            if ex_rates.size == 0 or np.any(ex_rates <= 0):
                raise ValueError(
                    f"{ds.h5_path}: exam_source_sampling_rate has empty or non-positive values"
                )
            source_sr = ex_rates
        else:
            raise ValueError(
                f"{ds.h5_path}: missing required sampling-rate HDF5 attributes "
                "['source_sampling_rate']"
            )

        g_starts = ds.exam_to_graph_start[exam_ids]
        g_ends = ds.exam_to_graph_end[exam_ids]
        beats_per_exam = (g_ends - g_starts).astype(np.int64)

        b_ptr = f["exam_beat_ptr"][:]
        n_ptr = f["exam_node_ptr"][:]
        n_leads_arr = popcount_u16(f["exam_lead_mask"][:])
        b_start = f["beat_start"][:]
        b_end = f["beat_end"][:]
        g_nn = f["graph_n_nodes"][:]
        t_ds = f["node_t_sample"]
        y_ds = f["node_y_q"]
        adj = ds.subgraph_representation.adjacency

        orig_parts: list[np.ndarray] = []
        reduced_parts: list[np.ndarray] = []
        epb_parts: list[np.ndarray] = []
        for ex_i, s, e in zip(exam_ids.tolist(), g_starts.tolist(), g_ends.tolist(), strict=True):
            b0, b1 = int(b_ptr[ex_i]), int(b_ptr[ex_i + 1])
            orig_b = (b_end[b0:b1].astype(np.int64) - b_start[b0:b1].astype(np.int64)) + 1
            orig_parts.append(np.tile(orig_b, int(n_leads_arr[ex_i])))
            red = g_nn[s:e].astype(np.int64)
            reduced_parts.append(red)
            n0, n1 = int(n_ptr[ex_i]), int(n_ptr[ex_i + 1])
            local_nptr = np.concatenate([[0], np.cumsum(red, dtype=np.int64)])
            t_slice = t_ds[n0:n1]
            y_slice = y_ds[n0:n1]
            if int(local_nptr[-1]) != t_slice.size or t_slice.size != y_slice.size:
                raise ValueError(
                    f"{ds.h5_path}: exam {ex_i} node count {int(local_nptr[-1])} "
                    f"disagrees with node slice length {t_slice.size}"
                )
            if adj == "temporal_chain":
                epb_parts.append(np.maximum(red - 1, 0))
            else:
                count_fn = (
                    dual_nvg_time_int_count_batch
                    if adj == "dual_visibility"
                    else nvg_time_int_count_batch
                )
                epb_parts.append(count_fn(t_slice, y_slice, local_nptr).astype(np.int64))

    return compute_reduction_stats_from_arrays(
        np.concatenate(orig_parts) if orig_parts else np.empty(0, dtype=np.int64),
        np.concatenate(reduced_parts) if reduced_parts else np.empty(0, dtype=np.int64),
        np.concatenate(epb_parts) if epb_parts else np.empty(0, dtype=np.int64),
        beats_per_exam,
        source_sr,
        target_sr,
    )


def measure_latency(
    model: nn.Module,
    dataset: ExamGraphDataset,
    device: torch.device,
    n_exams: int = 200,
    warmup: int = 10,
) -> dict[str, object]:
    model.eval()
    n_available = len(dataset)
    n_measure = min(n_exams, n_available)
    times_ms: list[float] = []
    with torch.no_grad():
        for i in range(warmup + n_measure):
            inputs = single_exam_inputs(dataset, i % n_available, device)
            if device.type == "cuda":
                start_ev = torch.cuda.Event(enable_timing=True)
                end_ev = torch.cuda.Event(enable_timing=True)
                start_ev.record()
                model(**inputs)
                end_ev.record()
                torch.cuda.synchronize()
                elapsed_ms = start_ev.elapsed_time(end_ev)
            else:
                t0 = time.perf_counter()
                model(**inputs)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if i >= warmup:
                times_ms.append(elapsed_ms)
    arr = np.array(times_ms, dtype=np.float64)
    return {
        "n_exams_measured": len(arr),
        "warmup": int(warmup),
        "device": str(device),
        "mean_ms": float(np.mean(arr)),
        "median_ms": float(np.median(arr)),
        "std_ms": float(np.std(arr)),
        "throughput_exams_per_s": float(1000.0 / np.mean(arr)),
    }


def measure_peak_memory(
    model: nn.Module,
    dataset: ExamGraphDataset,
    device: torch.device,
    n_exams: int = 50,
) -> dict[str, object]:
    if device.type != "cuda":
        return {
            "device": str(device),
            "max_memory_allocated_mb": None,
            "note": "Peak-memory measurement requires a CUDA device.",
        }
    model.eval()
    n = min(n_exams, len(dataset))
    max_peak_bytes = max_peak_idx = max_peak_n_nodes = max_peak_n_edges = 0
    with torch.no_grad():
        for i in range(n):
            inputs = single_exam_inputs(dataset, i, device)
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
            model(**inputs)
            peak = torch.cuda.max_memory_allocated(device)
            if peak > max_peak_bytes:
                max_peak_bytes = peak
                max_peak_idx = i
                max_peak_n_nodes = int(inputs["x"].shape[0])
                max_peak_n_edges = int(inputs["edge_index"].shape[1])
    return {
        "device": str(device),
        "n_exams_sampled": int(n),
        "max_memory_allocated_mb": float(max_peak_bytes) / (1024**2),
        "worst_case_exam_idx": int(max_peak_idx),
        "worst_case_n_nodes": int(max_peak_n_nodes),
        "worst_case_n_edges": int(max_peak_n_edges),
    }


def measure_flops(
    model: nn.Module,
    dataset: ExamGraphDataset,
    n_exams: int = 50,
) -> dict[str, object]:
    from torch.utils.flop_counter import FlopCounterMode

    model.eval()
    cpu_device = torch.device("cpu")
    first_param = next(model.parameters(), None)
    original_device = first_param.device if first_param is not None else cpu_device
    n = min(n_exams, len(dataset))
    inputs_list = [single_exam_inputs(dataset, i, cpu_device) for i in range(n)]
    flops_list: list[int] = []
    try:
        model.to(cpu_device)
        for inputs in inputs_list:
            with FlopCounterMode(display=False) as fc, torch.no_grad():
                model(**inputs)
            flops_list.append(int(fc.get_total_flops()))
    finally:
        model.to(original_device)
    arr = np.array(flops_list, dtype=np.float64)
    return {
        "n_exams_measured": int(n),
        "mean_flops": float(np.mean(arr)),
        "median_flops": float(np.median(arr)),
        "std_flops": float(np.std(arr)),
        "unit": "FLOPs (multiply-add = 2 ops; MACs = FLOPs / 2)",
        "coverage_note": _FLOPS_COVERAGE_NOTE,
    }


def format_params_human(n: int) -> str:
    if n >= 1_000_000_000:
        return f"{n / 1_000_000_000:.2f}B"
    if n >= 1_000_000:
        return f"{n / 1_000_000:.2f}M"
    if n >= 1_000:
        return f"{n / 1_000:.2f}K"
    return str(n)
