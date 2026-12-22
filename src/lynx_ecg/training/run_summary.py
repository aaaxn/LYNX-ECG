"""The facts of a training run that are known before it starts."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from rich.console import Console
from rich.table import Table
from torch import nn

from lynx_ecg.config.training import TrainPreset
from lynx_ecg.training import ddp
from lynx_ecg.training.graph_file import GraphFile
from lynx_ecg.training.splits import Split


def _part_size(file: GraphFile, exams: np.ndarray, adjacency: str) -> dict[str, int]:
    return {
        "exams": len(exams),
        "graphs": int(np.diff(file.graph_ptr)[exams].sum()),
        "subgraph_edges": int(file.edges_per_exam(adjacency)[exams].sum()),
    }


def _prevalence(labels: np.ndarray) -> list[dict[str, float]]:
    return [
        {"count": count, "pct": count / max(len(labels), 1) * 100.0}
        for count in labels.sum(axis=0, dtype=np.int64).tolist()
    ]


def build_run_summary(
    preset: TrainPreset,
    file: GraphFile,
    split: Split,
    absent: dict[str, int],
    test_file: GraphFile | None,
    model: nn.Module,
    device: torch.device,
) -> dict[str, Any]:
    names, adjacency = file.class_names, preset.subgraph_representation.adjacency
    train, val, test_part = (split.part(part, file) for part in ("train", "val", "test"))
    no_exam = np.empty(0, dtype=np.int64)
    test = _part_size(file, no_exam, adjacency)
    labels = {"train": file.labels[train], "val": file.labels[val], "test": file.labels[no_exam]}
    if test_file is not None:
        test = _part_size(test_file, np.arange(test_file.num_exams), adjacency)
        labels["test"] = test_file.labels

    prevalence = {part: _prevalence(values) for part, values in labels.items()}
    positives = [row["count"] for row in prevalence["train"]]
    parameters = {
        "total": sum(p.numel() for p in model.parameters()),
        "trainable": sum(p.numel() for p in model.parameters() if p.requires_grad),
    }
    num_positive = int(labels["train"].any(axis=1).sum())
    pool = {"n_pos": num_positive, "n_neg": len(train) - num_positive}
    epoch = pool if preset.sampling.n_neg is None else pool | {"n_neg": preset.sampling.n_neg}
    split_summary: dict[str, Any] = {"name": split.name}
    if split.name in preset.split_paths:
        split_summary["path"] = preset.split_paths[split.name]
    summary: dict[str, Any] = {
        "dataset": {
            "path": preset.dataset_path,
            "exams": file.num_exams,
            "beat_graphs": file.num_graphs,
            "sampling_rate_hz": file.sampling_rate,
            "leads": file.num_leads,
            "representation_provenance": {
                name: file.fingerprint[name]
                for name in ("graph_type", "graph_x_axis", "node_reduction")
            },
        },
        "subgraph_representation": preset.subgraph_representation.model_dump(),
        "splits": {
            "train": _part_size(file, train, adjacency),
            "val": _part_size(file, val, adjacency),
            "test": test,
        },
        "classes": {"count": len(names), "names": names},
        "prevalence": {
            name: {
                **{part: rows[c] for part, rows in prevalence.items()},
                "pos_weight_train": (len(train) - positives[c]) / positives[c]
                if positives[c]
                else None,
            }
            for c, name in enumerate(names)
        },
        "model": preset.model.model_dump() | {"parameter_count": parameters},
        "runtime": {
            "device": str(device),
            "world_size": ddp.world_size(),
            "batch_size": preset.optim.batch_size,
            "num_workers": preset.optim.num_workers,
            "seed": preset.optim.seed,
        },
        "sampling": {
            "mode": preset.sampling.mode,
            "cyclic_ipw": preset.sampling.cyclic_ipw,
            "pool": pool,
            "per_epoch": {"exams": sum(epoch.values()), **epoch},
        },
        "split": {
            **split_summary,
            "ids_absent_from_dataset": absent,
            "test_part": {
                "exams": len(test_part),
                "positives": dict(
                    zip(names, file.labels[test_part].sum(axis=0).tolist(), strict=True)
                ),
            },
        },
    }
    if test_file is not None:
        summary["test_dataset"] = {
            "path": preset.test_dataset_path,
            "exams": test_file.num_exams,
            "beat_graphs": test_file.num_graphs,
        }
    return summary


def print_run_summary(summary: dict[str, Any]) -> None:
    console = Console()
    dataset, sampling, runtime = summary["dataset"], summary["sampling"], summary["runtime"]
    console.print(f"[bold]data[/bold]      {dataset['path']}, {dataset['exams']} exams")
    console.print(f"[bold]beat graph[/bold] {summary['subgraph_representation']}")
    console.print(f"[bold]split[/bold]     {summary['split']}")
    console.print(f"[bold]sampling[/bold]  {sampling}")
    console.print(f"[bold]model[/bold]     {summary['model']['parameter_count']['total']:,} params")
    console.print(f"[bold]runtime[/bold]   {runtime}")
    table = Table("", *summary["splits"])
    for size in ("exams", "graphs", "subgraph_edges"):
        table.add_row(size, *(f"{part[size]:,}" for part in summary["splits"].values()))
    table.add_section()
    for name, row in summary["prevalence"].items():
        cells = (row[part] for part in summary["splits"])
        table.add_row(name, *(f"{cell['count']:,} ({cell['pct']:.1f}%)" for cell in cells))
    console.print(table)
