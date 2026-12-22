"""Measure the parameters, graph reduction, latency, memory and FLOPs of a checkpoint."""

from __future__ import annotations

import argparse
from pathlib import Path

from lynx_ecg.evaluation.efficiency import (
    count_parameters,
    graph_reduction_stats,
    measure_flops,
    measure_latency,
    measure_peak_memory,
)
from lynx_ecg.evaluation.predict import open_checkpoint, resolve_device
from lynx_ecg.files import write_json_atomic


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--n-exams", type=int, default=200, help="exams of the latency")
    parser.add_argument("--warmup", type=int, default=10, help="passes before the latency")
    parser.add_argument("--n-flops-exams", type=int, default=50)
    parser.add_argument("--n-memory-exams", type=int, default=50)
    parser.add_argument("--output", type=Path, help="default: reports/efficiency/CKPT.json")
    args = parser.parse_args()
    if min(args.n_exams, args.n_flops_exams, args.n_memory_exams) < 1 or args.warmup < 0:
        parser.error("the numbers of exams must be at least 1 and --warmup at least 0")

    device = resolve_device(args.device)
    _, model, dataset = open_checkpoint(args.ckpt, args.dataset, device)
    results = {
        "n_exams_total": dataset.file.num_exams,
        "device": str(device),
        "class_names": dataset.file.class_names,
        "parameters": count_parameters(model),
        "graph_reduction": graph_reduction_stats(dataset),
        "latency": measure_latency(model, dataset, device, args.n_exams, args.warmup),
        "peak_memory": measure_peak_memory(model, dataset, device, args.n_memory_exams),
        "flops": measure_flops(model, dataset, args.n_flops_exams),
    }
    parameters = {
        "checkpoint": str(args.ckpt.resolve()),
        "dataset": str(args.dataset.resolve()),
        "device": args.device,
        "n_exams": args.n_exams,
        "warmup": args.warmup,
        "n_flops_exams": args.n_flops_exams,
        "n_memory_exams": args.n_memory_exams,
    }
    output = args.output or Path("reports/efficiency") / f"{args.ckpt.stem}.json"
    write_json_atomic(output, {"parameters": parameters, "results": results})

    graphs, latency = results["graph_reduction"], results["latency"]
    print(f"parameters: {results['parameters']['total']:,}")
    for name in ("original_nodes_per_beat", "reduced_nodes_per_beat", "edges_per_beat"):
        print(f"{name}: {graphs[name]['mean']:.1f} mean, {graphs[name]['median']:.1f} median")
    print(f"nodes removed: {graphs['reduction_fraction_resampled']['mean']:.1%}")
    print(f"latency: {latency['mean_ms']:.2f} ms, {latency['throughput_exams_per_s']:.1f} exams/s")
    if (memory := results["peak_memory"]["max_memory_allocated_mb"]) is not None:
        print(f"peak memory: {memory:.1f} MB")
    print(f"FLOPs: {results['flops']['mean_flops'] / 1e9:.3f} G")
    print(f"report written to {output}")


if __name__ == "__main__":
    main()
