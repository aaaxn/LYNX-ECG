from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from config.train_models import TrainPreset

BANNER_WIDTH = 100
SECTION_LABEL_WIDTH = 10


@dataclass(frozen=True)
class RepresentationProvenance:
    """Stored-graph lineage of the training HDF5, mirrored into the summary."""

    graph_type: str
    graph_x_axis: str
    node_reduction: dict[str, Any]


def _normalize_class_name(name: Any) -> str:
    if isinstance(name, bytes):
        return name.decode("utf-8")
    return str(name)


def _pos_weight(pos: int, total: int) -> float | None:
    if pos <= 0:
        return None
    return float(total - pos) / float(pos)


def _split_prevalence(
    exam_labels: np.ndarray,
    indices: np.ndarray,
) -> list[dict[str, float | int]]:
    if indices.size == 0:
        return [{"count": 0, "pct": 0.0} for _ in range(exam_labels.shape[1])]
    sub = exam_labels[indices]
    total = int(indices.size)
    counts = sub.sum(axis=0).astype(np.int64)
    return [
        {"count": int(c), "pct": float(c) / total * 100.0 if total > 0 else 0.0} for c in counts
    ]


def build_run_summary(
    *,
    preset: TrainPreset,
    dataset_path: str | Path,
    sampling_rate: int,
    total_exams: int,
    total_graphs: int,
    num_leads: int,
    class_names: Sequence[Any],
    exam_labels: np.ndarray,
    graphs_per_exam: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    device: str,
    world_size: int,
    representation_provenance: RepresentationProvenance,
    edges_per_exam: np.ndarray | None = None,
    model_parameter_count: int | None = None,
    trainable_parameter_count: int | None = None,
) -> dict[str, Any]:
    """Compute the run-summary dict."""
    names = [_normalize_class_name(n) for n in class_names]
    num_classes = len(names)
    if exam_labels.shape[1] != num_classes:
        raise ValueError(
            f"exam_labels.shape[1]={exam_labels.shape[1]} != len(class_names)={num_classes}"
        )

    if edges_per_exam is not None and edges_per_exam.shape != graphs_per_exam.shape:
        raise ValueError("edges_per_exam and graphs_per_exam must have the same per-exam shape")
    splits: dict[str, dict[str, int]] = {}
    for name, idx in (("train", train_idx), ("val", val_idx), ("test", test_idx)):
        splits[name] = {
            "exams": int(idx.size),
            "graphs": int(graphs_per_exam[idx].sum()) if idx.size else 0,
        }
        if edges_per_exam is not None:
            splits[name]["subgraph_edges"] = int(edges_per_exam[idx].sum()) if idx.size else 0

    train_prev = _split_prevalence(exam_labels, train_idx)
    val_prev = _split_prevalence(exam_labels, val_idx)
    test_prev = _split_prevalence(exam_labels, test_idx)

    prevalence: dict[str, dict[str, Any]] = {}
    for cls_idx, cls_name in enumerate(names):
        train_count = int(train_prev[cls_idx]["count"])
        prevalence[cls_name] = {
            "train": train_prev[cls_idx],
            "val": val_prev[cls_idx],
            "test": test_prev[cls_idx],
            "pos_weight_train": _pos_weight(train_count, int(train_idx.size)),
        }

    model_summary = preset.model.model_dump()
    if model_parameter_count is not None or trainable_parameter_count is not None:
        if model_parameter_count is None or trainable_parameter_count is None:
            raise ValueError("model and trainable parameter counts must be provided together")
        if not 0 <= trainable_parameter_count <= model_parameter_count:
            raise ValueError(
                "parameter counts must satisfy 0 <= trainable <= total, got "
                f"trainable={trainable_parameter_count}, total={model_parameter_count}"
            )
        model_summary["parameter_count"] = {
            "total": int(model_parameter_count),
            "trainable": int(trainable_parameter_count),
        }

    summary: dict[str, Any] = {
        "dataset": {
            "path": str(dataset_path),
            "exams": int(total_exams),
            "beat_graphs": int(total_graphs),
            "sampling_rate_hz": int(sampling_rate),
            "leads": int(num_leads),
            "representation_provenance": asdict(representation_provenance),
        },
        "subgraph_representation": preset.subgraph_representation.model_dump(),
        "splits": splits,
        "classes": {"count": num_classes, "names": names},
        "prevalence": prevalence,
        "model": model_summary,
        "runtime": {
            "device": str(device),
            "world_size": int(world_size),
            "batch_size": int(preset.optim.batch_size),
            "num_workers": int(preset.optim.num_workers),
            "seed": int(preset.optim.seed),
        },
    }

    is_pos = exam_labels[train_idx].sum(axis=1) > 0
    pool = {"n_pos": int(is_pos.sum()), "n_neg": int((~is_pos).sum())}
    if preset.sampling.mode == "dynamic_pos_neg":
        assert preset.sampling.n_neg is not None
        per_epoch = {"n_pos": pool["n_pos"], "n_neg": int(preset.sampling.n_neg)}
    else:
        per_epoch = dict(pool)
    summary["sampling"] = {
        "mode": preset.sampling.mode,
        "cyclic_ipw": bool(preset.sampling.cyclic_ipw),
        "pool": pool,
        "per_epoch": {"exams": per_epoch["n_pos"] + per_epoch["n_neg"], **per_epoch},
    }

    return summary


def _fmt_pos_weight(pw: float | None) -> str:
    if pw is None:
        return "inf"
    return f"{pw:.2f}"


def _fmt_count_pct(cell: dict[str, float | int]) -> str:
    return f"{int(cell['count']):>5d} ({float(cell['pct']):4.1f}%)"


def format_run_summary(summary: dict[str, Any]) -> str:
    """Render the banner string."""
    rule = "═" * BANNER_WIDTH
    label = " run summary "
    pad = (BANNER_WIDTH - len(label)) // 2
    lines = ["═" * pad + label + "═" * (BANNER_WIDTH - pad - len(label))]

    def section(name: str, body: list[str]) -> None:
        for i, line in enumerate(body):
            lines.append(
                (f"{name:<{SECTION_LABEL_WIDTH}}" if i == 0 else " " * SECTION_LABEL_WIDTH) + line
            )
        lines.append("")

    ds, prov, rep, split, sp = (
        summary["dataset"],
        summary["dataset"]["representation_provenance"],
        summary["subgraph_representation"],
        summary.get("split"),
        summary["splits"],
    )
    section(
        "dataset",
        [
            ds["path"],
            f"exams={ds['exams']}  beat-graphs={ds['beat_graphs']}  sampling_rate={ds['sampling_rate_hz']}Hz  leads={ds['leads']}",
        ],
    )
    section(
        "provenance",
        [
            f"graph_type={prov['graph_type']}  graph_x_axis={prov['graph_x_axis']}",
            f"node_reduction={json.dumps(prov['node_reduction'], sort_keys=True)}",
        ],
    )
    section("subgraph", [f"adjacency={rep['adjacency']}  edge_attributes={rep['edge_attributes']}"])
    if split is not None:
        section(
            "split",
            [
                f"{split['name']}"
                + (f"  path={split['path']}" if "path" in split else "")
                + f"  test_part={split['test_part']['exams']} exams",
                "split exams absent from the dataset: "
                + "  ".join(f"{p}={n}" for p, n in split["ids_absent_from_dataset"].items()),
            ],
        )
    total_exams = sp["train"]["exams"] + sp["val"]["exams"] + sp["test"]["exams"]
    pct = lambda n: f"{(n / total_exams * 100.0) if total_exams else 0.0:4.1f}%"  # noqa: E731
    section(
        "splits",
        [
            f"{k:<5}={sp[k]['exams']:>5d} ({pct(sp[k]['exams'])})  graphs={sp[k]['graphs']}"
            + (f"  subgraph-edges={sp[k]['subgraph_edges']}" if "subgraph_edges" in sp[k] else "")
            for k in ("train", "val", "test")
        ],
    )
    cls = summary["classes"]
    section("classes", [f"{cls['count']}: {cls['names']}"])
    name_w = max((len(n) for n in cls["names"]), default=8)
    name_w = max(name_w, 8)
    prev_rows = [
        f"  {'class':<{name_w}}  {'train':>14}  {'val':>14}  {'test':>14}  pos_weight(train)"
    ]
    for name in cls["names"]:
        r = summary["prevalence"][name]
        prev_rows.append(
            f"  {name:<{name_w}}  {_fmt_count_pct(r['train']):>14}  {_fmt_count_pct(r['val']):>14}  "
            f"{_fmt_count_pct(r['test']):>14}  {_fmt_pos_weight(r['pos_weight_train']):>10}"
        )
    section("prevalence", prev_rows)
    m = summary["model"]
    section(
        "model",
        [
            f"LynxECGModel | hidden={m['hidden_channels']}  beat_gps_layers={m['beat_encoder']['layers']}  "
            f"axial_layers={m['axial_layers']}  axial_lead_layers={m['axial_lead_layers']}  axial_heads={m['axial_heads']}"
            + (f"  params={m['parameter_count']['total']:,}" if "parameter_count" in m else "")
        ],
    )
    samp = summary["sampling"]
    pool, epoch = samp["pool"], samp["per_epoch"]
    desc = (
        "all positives + cyclic negative ring with exact IPW BCE"
        if samp["mode"] == "dynamic_pos_neg" and samp.get("cyclic_ipw")
        else {
            "natural": "every train exam once per epoch",
            "dynamic_pos_neg": "all positives + fresh negatives each epoch",
        }[samp["mode"]]
    )
    section(
        "sampling",
        [
            f"{samp['mode']}: {desc}",
            f"pool: n_pos={pool['n_pos']}  n_neg={pool['n_neg']}",
            f"per_epoch: exams={epoch['exams']}  n_pos={epoch['n_pos']}  n_neg={epoch['n_neg']}",
        ],
    )
    rt = summary["runtime"]
    lines.pop()  # keep runtime flush before closing rule
    lines.append("")
    section(
        "runtime",
        [
            f"device={rt['device']}  world_size={rt['world_size']}  batch_size={rt['batch_size']}  num_workers={rt['num_workers']}  seed={rt['seed']}"
        ],
    )
    lines[-1] = rule
    return "\n".join(lines)


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def write_run_summary(summary: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        json.dump(_json_safe(summary), f, indent=2)


def write_preset_snapshot(preset: TrainPreset, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        json.dump(preset.model_dump(), f, indent=2)
