from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from ecg_paired_predictions import (
    combine_paired_prediction_cohorts,
    load_paired_prediction_cohort,
    write_paired_prediction_cohort,
)
from training.metrics import PRIMARY_METRIC_KEYS, compute_metrics
from training.paired_model_bootstrap import (
    paired_model_bootstrap,
    paper_metric_values,
    summarize_model_metrics,
)

pytestmark = pytest.mark.unit


def _sources(models: tuple[str, ...], seeds: tuple[int, ...]) -> list[dict[str, object]]:
    return [{"model": m, "seed": s, "kind": "test_prediction"} for m in models for s in seeds]


def _write_cohort(
    path: Path,
    *,
    models: tuple[str, ...] = ("Baseline",),
    seeds: tuple[int, ...] = (7, 11),
    ids: tuple[str, ...] = ("e1", "e2", "e3", "e4"),
    offset: float = 0.0,
):
    y_true = np.array([[1, 0], [0, 1], [1, 1], [0, 0]], dtype=np.uint8)
    base = np.array(
        [
            [[0.9, 0.1], [0.2, 0.8], [0.8, 0.7], [0.1, 0.2]],
            [[0.8, 0.2], [0.1, 0.9], [0.7, 0.8], [0.2, 0.1]],
        ],
        dtype=np.float64,
    )
    return write_paired_prediction_cohort(
        path,
        dataset="Tiny",
        ids=ids,
        labels=("A", "B"),
        y_true=y_true,
        models=models,
        seeds=seeds,
        y_prob=np.stack([base + offset for _ in models], axis=0),
        thresholds=np.full((len(models), len(seeds), 2), 0.4),
        sources=_sources(models, seeds),
    )


def test_paired_prediction_cohort_round_trip_combine_and_guards(tmp_path: Path) -> None:
    baseline = _write_cohort(tmp_path / "baseline.npz")
    loaded = load_paired_prediction_cohort(tmp_path / "baseline.npz")
    assert loaded.dataset == "Tiny" and loaded.models == ("Baseline",) and loaded.seeds == (7, 11)
    np.testing.assert_allclose(loaded.y_prob, baseline.y_prob)

    ours = _write_cohort(tmp_path / "ours.npz", models=("Ours",), offset=-0.02)
    combined = combine_paired_prediction_cohorts((baseline, ours))
    assert combined.models == ("Baseline", "Ours") and combined.y_prob.shape == (2, 2, 4, 2)

    reordered = _write_cohort(
        tmp_path / "reordered.npz", models=("Other",), ids=("e2", "e1", "e3", "e4")
    )
    with pytest.raises(ValueError, match="exam ID order differs"):
        combine_paired_prediction_cohorts((baseline, reordered))
    with pytest.raises(ValueError, match="duplicate models"):
        combine_paired_prediction_cohorts((baseline, baseline))
    with pytest.raises(ValueError, match="Cartesian product"):
        write_paired_prediction_cohort(
            tmp_path / "bad.npz",
            dataset="Tiny",
            ids=("e1",),
            labels=("A",),
            y_true=np.array([[1]], np.uint8),
            models=("M",),
            seeds=(1, 2),
            y_prob=np.array([[[[0.8]], [[0.7]]]]),
            thresholds=np.full((1, 2, 1), 0.5),
            sources=_sources(("M",), (1,)),
        )

    with np.load(tmp_path / "baseline.npz", allow_pickle=False) as arc:
        members = {k: np.asarray(arc[k]) for k in arc.files}
    meta = json.loads(str(members["metadata_json"].item()))
    meta["seeds"] = [11, 7]
    members["metadata_json"] = np.asarray(json.dumps(meta), dtype=np.str_)
    with (tmp_path / "corrupt.npz").open("wb") as stream:
        np.savez(stream, **members)
    with pytest.raises(ValueError, match=r"metadata\.seeds does not match"):
        load_paired_prediction_cohort(tmp_path / "corrupt.npz")


def test_probability_metrics_and_paired_bootstrap() -> None:
    rng = np.random.default_rng(19)
    labels = (rng.random((200, 3)) < np.array([0.2, 0.4, 0.6])).astype(np.uint8)
    probs = rng.uniform(0.01, 0.99, size=labels.shape)
    thresholds = np.array([0.3, 0.5, 0.7])
    expected = compute_metrics(
        labels, np.log(probs / (1.0 - probs)), class_names=("A", "B", "C"), threshold=thresholds
    )
    observed = paper_metric_values(labels, probs, thresholds)
    for key in PRIMARY_METRIC_KEYS:
        assert observed[key] == pytest.approx(expected[key], abs=1e-12)

    y = np.array([[0], [0], [1], [1]], dtype=np.uint8)
    scores = {
        "Ours": np.array([[[0.1], [0.2], [0.8], [0.9]], [[0.2], [0.3], [0.7], [0.8]]]),
        "Baseline": np.full((2, 4, 1), 0.5),
    }
    th = {"Ours": np.full((2, 1), 0.5), "Baseline": np.full((2, 1), 0.4)}
    summary = summarize_model_metrics(y, scores, th, seeds=(7, 11))
    intervals = paired_model_bootstrap(
        y, scores, th, reference_model="Ours", n_boot=50, alpha=0.05, seed=3
    )
    assert summary["Ours"]["mean"]["f1/macro"] == pytest.approx(1.0)
    assert summary["Baseline"]["mean"]["f1/macro"] == pytest.approx(2 / 3)
    assert intervals["Baseline"]["f1/macro"].point == pytest.approx(1 / 3)
