from __future__ import annotations

import json

import numpy as np
import pytest

from config.train_models import SamplingConfig, TrainPreset
from training.run_summary import (
    RepresentationProvenance,
    build_run_summary,
    format_run_summary,
    write_run_summary,
)

pytestmark = pytest.mark.unit

_PROVENANCE = RepresentationProvenance(
    graph_type="natural",
    graph_x_axis="time_int",
    node_reduction={"method": "vw_pip", "target_nodes": 20, "pip_steps": 3, "metric": "l2"},
)


def _preset() -> TrainPreset:
    return TrainPreset.model_validate(
        {
            "run_name": "demo",
            "dataset_path": "/data/x.h5",
            "test_dataset_path": "/data/test.h5",
            "split": "split_paper",
            "split_paths": {"split_paper": "splits/test.csv"},
            "results_dir": "results",
            "model": {
                "hidden_channels": 32,
                "beat_encoder": {"layers": 1, "mlp_hidden": 64, "heads": 4},
                "axial_layers": 1,
                "axial_lead_layers": 1,
                "axial_heads": 4,
            },
            "optim": {"epochs": 1, "batch_size": 4, "num_workers": 0, "seed": 42},
            "ddp": {"launcher": "single", "gpus": 1},
        }
    )


def _toy_dataset() -> dict:
    exam_labels = np.zeros((10, 3), dtype=np.uint8)
    exam_labels[:7, 0] = 1
    exam_labels[::2, 1] = 1
    return {
        "exam_labels": exam_labels,
        "graphs_per_exam": np.full(10, 4, dtype=np.int64),
        "train_idx": np.arange(0, 8, dtype=np.int64),
        "val_idx": np.array([8], dtype=np.int64),
        "test_idx": np.array([9], dtype=np.int64),
        "class_names": ["A", "B", "C"],
    }


def _summary(fx: dict, *, preset: TrainPreset, **options) -> dict:
    return build_run_summary(
        preset=preset,
        dataset_path="/data/x.h5",
        sampling_rate=500,
        total_exams=10,
        total_graphs=40,
        num_leads=12,
        class_names=fx["class_names"],
        exam_labels=fx["exam_labels"],
        graphs_per_exam=fx["graphs_per_exam"],
        train_idx=fx["train_idx"],
        val_idx=fx["val_idx"],
        test_idx=fx["test_idx"],
        device="cpu",
        world_size=1,
        representation_provenance=_PROVENANCE,
        **options,
    )


def test_build_run_summary_shape_prevalence_edges_and_json_sanitization(tmp_path) -> None:
    fx = _toy_dataset()
    payload = _preset().model_dump()
    payload["subgraph_representation"] = {"adjacency": "temporal_chain", "edge_attributes": "zero"}
    preset = TrainPreset.model_validate(payload)
    edges = np.arange(10, 20, dtype=np.int64)
    s = _summary(
        {**fx, "class_names": [b"A", b"B", b"C"]},
        preset=preset,
        model_parameter_count=1234,
        trainable_parameter_count=1200,
        edges_per_exam=edges,
    )
    assert s["dataset"]["exams"] == 10 and s["dataset"]["beat_graphs"] == 40
    assert s["dataset"]["representation_provenance"]["graph_x_axis"] == "time_int"
    assert s["subgraph_representation"] == {
        "adjacency": "temporal_chain",
        "edge_attributes": "zero",
    }
    assert s["splits"]["train"] == {
        "exams": 8,
        "graphs": 32,
        "subgraph_edges": int(edges[:8].sum()),
    }
    assert s["classes"] == {"count": 3, "names": ["A", "B", "C"]}
    assert s["model"]["parameter_count"] == {"total": 1234, "trainable": 1200}
    assert s["prevalence"]["A"]["train"]["count"] == 7 and s["prevalence"]["A"][
        "pos_weight_train"
    ] == pytest.approx(1 / 7)
    assert s["prevalence"]["C"]["pos_weight_train"] is None

    s["prevalence"]["A"]["pos_weight_train"] = float("inf")
    out = tmp_path / "run_summary.json"
    write_run_summary(s, out)
    loaded = json.loads(out.read_text())
    assert loaded["prevalence"]["A"]["pos_weight_train"] is None

    with pytest.raises(ValueError, match=r"exam_labels.shape\[1\]"):
        _summary({**fx, "exam_labels": fx["exam_labels"][:, :2]}, preset=preset)


@pytest.mark.parametrize(
    ("sampling", "n_neg_per_epoch"),
    [
        (SamplingConfig(), None),
        (SamplingConfig(mode="dynamic_pos_neg", n_neg=1), 1),
        (SamplingConfig(mode="dynamic_pos_neg", n_neg=1, cyclic_ipw=True), 1),
    ],
)
def test_build_run_summary_records_epoch_composition(sampling, n_neg_per_epoch) -> None:
    fx = _toy_dataset()
    s = _summary(fx, preset=_preset().model_copy(update={"sampling": sampling}))
    n_pos = int((fx["exam_labels"][fx["train_idx"]].sum(axis=1) > 0).sum())
    n_neg = len(fx["train_idx"]) - n_pos
    epoch_neg = n_neg if n_neg_per_epoch is None else n_neg_per_epoch
    assert s["sampling"] == {
        "mode": sampling.mode,
        "cyclic_ipw": sampling.cyclic_ipw,
        "pool": {"n_pos": n_pos, "n_neg": n_neg},
        "per_epoch": {"exams": n_pos + epoch_neg, "n_pos": n_pos, "n_neg": epoch_neg},
    }
    s["split"] = {
        "name": "split_normal",
        "ids_absent_from_dataset": {"train": 0, "val": 0, "test": 0},
        "test_part": {"exams": 1, "positives": {"A": 0, "B": 1, "C": 0}},
    }
    formatted = format_run_summary(s)
    assert f"{sampling.mode}:" in formatted
    assert ("cyclic negative ring with exact IPW BCE" in formatted) is sampling.cyclic_ipw
