"""Size, speed and memory of a model, and how much the graphs reduce the signal."""

from __future__ import annotations

import time
from typing import Any

import h5py
import numpy as np
import torch
from torch.utils.flop_counter import FlopCounterMode

from lynx_ecg.model.lynx import LynxECGModel
from lynx_ecg.training.dataset import ExamGraphDataset

_EXAMS_PER_READ = 512


def _stats(values: np.ndarray, label: str | None = None) -> dict[str, Any]:
    stats = {"mean": np.mean(values), "median": np.median(values), "std": np.std(values)}
    named = {name: float(value) for name, value in stats.items()}
    return named if label is None else {**named, "label": label}


def count_parameters(model: LynxECGModel) -> dict[str, Any]:
    parts = {
        name: sum(p.numel() for p in part.parameters()) for name, part in model.named_children()
    }
    return {"total": sum(p.numel() for p in model.parameters()), "submodules": parts}


def graph_reduction_stats(dataset: ExamGraphDataset) -> dict[str, Any]:
    """Nodes and edges per beat, against the samples of the beat before the reduction."""
    file, exams = dataset.file, dataset.exams
    with h5py.File(file.path, "r") as h5:
        if "source_sampling_rate" in h5.attrs:
            source_rates = np.full(len(exams), int(h5.attrs["source_sampling_rate"]))
        else:
            source_rates = h5["exam_source_sampling_rate"][:][exams].astype(np.int64)
    rate, rates = file.sampling_rate, np.unique(source_rates).tolist()
    native = f"{rates[0]} Hz" if len(rates) == 1 else f"mixed-rate ({'/'.join(map(str, rates))} Hz)"

    beats = np.diff(file.beat_ptr)[exams]
    graphs = np.diff(file.graph_ptr)[exams]
    samples = file.beat_end.astype(np.int64) - file.beat_start.astype(np.int64) + 1
    original = np.concatenate(
        [
            np.tile(samples[start : start + count], total // count)
            for start, count, total in zip(file.beat_ptr[exams], beats, graphs, strict=True)
        ]
    ).astype(np.float64)
    node_counts, edge_counts = [], []
    for start in range(0, len(exams), _EXAMS_PER_READ):
        batch = dataset.__getitems__(range(start, min(start + _EXAMS_PER_READ, len(exams))))
        node_counts.append(batch.graph_nodes.numpy())
        edge_counts.append(batch.graph_edges.numpy())
    nodes = np.concatenate(node_counts).astype(np.int64)
    edges = np.concatenate(edge_counts).astype(np.int64)
    first = np.cumsum(graphs) - graphs
    kept = nodes / original
    kept_native = nodes / (original * np.repeat(source_rates, graphs) / rate)
    resampled, native = (
        f"(vs {rate} Hz resampled baseline)",
        f"(vs implied {native} native baseline)",
    )
    return {
        "n_graphs": len(nodes),
        "n_exams": len(exams),
        "target_sampling_rate_hz": rate,
        "source_sampling_rate_hz": rates[0] if len(rates) == 1 else rates,
        "original_nodes_per_beat": _stats(original),
        "reduced_nodes_per_beat": _stats(nodes),
        "retained_fraction_resampled": _stats(kept, f"fraction of nodes KEPT {resampled}"),
        "reduction_fraction_resampled": _stats(
            1.0 - kept, f"fraction of nodes REMOVED {resampled}"
        ),
        "retained_fraction_native": _stats(kept_native, f"fraction of nodes KEPT {native}"),
        "reduction_fraction_native": _stats(
            1.0 - kept_native, f"fraction of nodes REMOVED {native}"
        ),
        "edges_per_beat": _stats(edges),
        "nodes_per_exam": _stats(np.add.reduceat(nodes, first)),
        "edges_per_exam": _stats(np.add.reduceat(edges, first)),
    }


def _one_exam(dataset: ExamGraphDataset, index: int, device: torch.device) -> dict[str, Any]:
    return dataset.__getitems__([index % len(dataset)]).model_inputs(device)


@torch.no_grad()
def measure_latency(
    model: LynxECGModel, dataset: ExamGraphDataset, device: torch.device, n_exams: int, warmup: int
) -> dict[str, Any]:
    """Time of the forward pass of one exam at a time, after ``warmup`` passes."""
    times = []
    for i in range(warmup + min(n_exams, len(dataset))):
        inputs = _one_exam(dataset, i, device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        started = time.perf_counter()
        model(**inputs)
        if device.type == "cuda":
            torch.cuda.synchronize()
        times.append((time.perf_counter() - started) * 1000.0)
    stats = _stats(np.array(times[warmup:]))
    return {
        "n_exams_measured": len(times) - warmup,
        "warmup": warmup,
        "device": str(device),
        **{f"{name}_ms": value for name, value in stats.items()},
        "throughput_exams_per_s": 1000.0 / stats["mean"],
    }


@torch.no_grad()
def measure_peak_memory(
    model: LynxECGModel, dataset: ExamGraphDataset, device: torch.device, n_exams: int
) -> dict[str, Any]:
    """The largest memory of the forward pass of one exam, weights included."""
    if device.type != "cuda":
        note = "Peak-memory measurement requires a CUDA device."
        return {"device": str(device), "max_memory_allocated_mb": None, "note": note}
    count, worst = min(n_exams, len(dataset)), (0, 0, 0, 0)
    for i in range(count):
        inputs = _one_exam(dataset, i, device)
        torch.cuda.reset_peak_memory_stats(device)
        model(**inputs)
        peak = torch.cuda.max_memory_allocated(device)
        worst = max(worst, (peak, i, len(inputs["x"]), inputs["edge_index"].size(1)))
    return {
        "device": str(device),
        "n_exams_sampled": count,
        "max_memory_allocated_mb": worst[0] / 1024**2,
        "worst_case_exam_idx": worst[1],
        "worst_case_n_nodes": worst[2],
        "worst_case_n_edges": worst[3],
    }


@torch.no_grad()
def measure_flops(model: LynxECGModel, dataset: ExamGraphDataset, n_exams: int) -> dict[str, Any]:
    """Count on the CPU, because the counter does not see the GPU kernels of this model."""
    device, cpu = next(model.parameters()).device, torch.device("cpu")
    model.to(cpu)
    counts = []
    for i in range(min(n_exams, len(dataset))):
        with FlopCounterMode(display=False) as counter:
            model(**_one_exam(dataset, i, cpu))
        counts.append(counter.get_total_flops())
    model.to(device)
    return {
        "n_exams_measured": len(counts),
        **{f"{name}_flops": value for name, value in _stats(np.array(counts)).items()},
        "unit": "FLOPs (multiply-add = 2 ops; MACs = FLOPs / 2)",
        "coverage_note": "A lower bound: only linear operations count, not the scatter ones.",
    }
