"""Efficiency quantification for a LynxECGModel checkpoint."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from training.efficiency import (
    count_parameters,
    format_params_human,
    graph_reduction_stats,
    measure_flops,
    measure_latency,
    measure_peak_memory,
)
from training.inference import load_checkpoint_and_dataset, resolve_device


def _format_source_sr(source_sr: int | Sequence[int]) -> str:
    if isinstance(source_sr, Sequence) and not isinstance(source_sr, (str, bytes)):
        return f"mixed-rate ({'/'.join(str(int(r)) for r in source_sr)} Hz)"
    return f"{int(source_sr)} Hz"


def _format_graph_reduction_section(s: dict[str, Any]) -> list[str]:
    target_sr, src_sr = (
        int(s["target_sampling_rate_hz"]),
        _format_source_sr(s["source_sampling_rate_hz"]),
    )
    rows = [
        (f"original nodes/beat ({target_sr} Hz)", s["original_nodes_per_beat"], ".1f"),
        ("reduced nodes/beat (VW-PIP)", s["reduced_nodes_per_beat"], ".1f"),
        (f"removed vs {target_sr} Hz", s["reduction_fraction_resampled"], ".4f"),
        (f"retained vs {target_sr} Hz", s["retained_fraction_resampled"], ".4f"),
        (f"removed vs native {src_sr}", s["reduction_fraction_native"], ".4f"),
        (f"retained vs native {src_sr}", s["retained_fraction_native"], ".4f"),
        ("edges/beat", s["edges_per_beat"], ".1f"),
        ("nodes/exam (reduced)", s["nodes_per_exam"], ".1f"),
        ("edges/exam", s["edges_per_exam"], ".1f"),
    ]
    return [
        f"  graphs: {int(s['n_graphs']):,} | exams: {int(s['n_exams']):,} | rate: {target_sr} Hz (native {src_sr})",
        *[
            f"  {label:<36}  {d['mean']:>8{fmt}}  {d['median']:>8{fmt}}  {d['std']:>8{fmt}}"
            for label, d, fmt in rows
        ],
    ]


def _int_min(lo: int):
    def _parse(v: str) -> int:
        n = int(v)
        if n < lo:
            raise argparse.ArgumentTypeError(f"must be >= {lo}, got {n}")
        return n

    return _parse


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Efficiency quantification for a LynxECGModel checkpoint."
    )
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--n-exams", type=_int_min(1), default=200)
    ap.add_argument("--warmup", type=_int_min(0), default=10)
    ap.add_argument("--n-flops-exams", type=_int_min(1), default=50)
    ap.add_argument("--n-memory-exams", type=_int_min(1), default=50)
    ap.add_argument("--output", type=Path, default=None)
    args = ap.parse_args()

    device = resolve_device(args.device)
    try:
        bundle = load_checkpoint_and_dataset(args.ckpt, args.dataset, device)
    except ValueError as exc:
        raise SystemExit(f"incompatible checkpoint/dataset: {exc}") from exc
    model, meta = bundle.model, bundle.meta
    results: dict[str, Any] = {
        "n_exams_total": meta.total_exams,
        "device": str(device),
        "class_names": list(meta.class_names),
    }

    with bundle:
        ds = bundle.dataset
        params = count_parameters(model)
        total = int(params["total"])
        print(
            f"EFFICIENCY: {args.ckpt.name} on {args.dataset.name} ({meta.total_exams} exams, {device})"
        )
        print(f"  params: {format_params_human(total)} ({total:,})")
        for name, count in params["submodules"].items():
            print(
                f"    {name:<26} {format_params_human(count):>8} ({100.0 * count / max(total, 1):.1f}%)"
            )
        results["parameters"] = params

        red = graph_reduction_stats(ds)
        for line in _format_graph_reduction_section(red):
            print(line)
        results["graph_reduction"] = red

        lat = measure_latency(model, ds, device, n_exams=args.n_exams, warmup=args.warmup)
        print(
            f"  latency: {lat['mean_ms']:.2f} ms mean ({lat['throughput_exams_per_s']:.1f} exams/s)"
        )
        results["latency"] = lat

        mem = measure_peak_memory(model, ds, device, n_exams=args.n_memory_exams)
        if mem["max_memory_allocated_mb"] is not None:
            print(f"  peak mem: {mem['max_memory_allocated_mb']:.2f} MB")
        results["peak_memory"] = mem

        flops = measure_flops(model, ds, n_exams=args.n_flops_exams)
        print(f"  FLOPs: {flops['mean_flops'] / 1e9:.3f} GFLOPs mean ({flops['coverage_note']})")
        results["flops"] = flops

    out_path = args.output or (Path("reports/efficiency") / f"{args.ckpt.stem}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    params_out = {
        k: str(v.resolve()) if isinstance(v, Path) else v
        for k, v in vars(args).items()
        if k != "output"
    }
    params_out["checkpoint"] = params_out.pop("ckpt")
    out_path.write_text(json.dumps({"parameters": params_out, "results": results}, indent=2))


if __name__ == "__main__":
    main()
