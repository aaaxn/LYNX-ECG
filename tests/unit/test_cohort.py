from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from lynx_ecg.evaluation.cohort import Cohort, combine_cohorts
from lynx_ecg.evaluation.compare import paired_bootstrap, summarize_seeds
from lynx_ecg.evaluation.metrics import PRIMARY_METRICS, compute_metrics

pytestmark = pytest.mark.unit


def _cohort(model: str = "ours", noise: float = 0.3, n_exams: int = 80) -> Cohort:
    rng = np.random.default_rng(int(noise * 10))
    y_true = (np.random.default_rng(1).random((n_exams, 2)) < 0.4).astype(np.uint8)
    y_prob = np.clip(y_true * 0.6 + 0.2 + rng.normal(0, noise, (1, 2, n_exams, 2)), 0, 1)
    return Cohort(
        dataset="tiny",
        ids=np.array([f"e{i}" for i in range(n_exams)]),
        labels=("A", "B"),
        y_true=y_true,
        models=(model,),
        seeds=(7, 11),
        y_prob=y_prob,
        thresholds=np.full((1, 2, 2), 0.4),
        kinds=("test_prediction",),
    )


def test_write_read_and_combine(tmp_path: Path) -> None:
    ours, other = _cohort(), _cohort("other", noise=0.5)
    ours.write(tmp_path / "ours.npz")
    loaded = Cohort.read(tmp_path / "ours.npz")
    for name, value in vars(ours).items():
        assert np.array_equal(getattr(loaded, name), value), name
    both = combine_cohorts([loaded, other])
    assert both.models == ("ours", "other") and both.y_prob.shape == (2, 2, 80, 2)
    assert np.array_equal(both.y_prob[1], other.y_prob[0])
    with pytest.raises(FileExistsError):
        ours.write(tmp_path / "ours.npz")


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"ids": np.array([f"e{i}" for i in range(80)])[::-1]}, "differ: ids"),
        ({"labels": ("B", "A")}, "differ: labels"),
        ({"seeds": (7, 12)}, "differ: seeds"),
        ({"models": ("ours",)}, "models has an empty or repeated value"),
    ],
)
def test_combine_refuses_other_exams_classes_seeds_or_a_repeated_model(change, message) -> None:
    with pytest.raises(ValueError, match=message):
        combine_cohorts([_cohort(), replace(_cohort("other"), **change)])


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"y_prob": np.zeros((1, 2, 79, 2))}, "y_prob must have shape"),
        ({"thresholds": np.full((1, 2, 2), np.nan)}, "thresholds must be from 0 to 1"),
        ({"y_true": np.full((80, 2), 0.5)}, "y_true must be 0 or 1"),
        ({"ids": np.array(["e"] * 80)}, "ids has an empty or repeated value"),
    ],
)
def test_malformed_cohorts_are_refused(change, message) -> None:
    with pytest.raises(ValueError, match=message):
        replace(_cohort(), **change)


def test_seed_summary_and_paired_bootstrap() -> None:
    ours, other = _cohort(), _cohort("other", noise=0.5)
    cohort = combine_cohorts([ours, other, replace(ours, models=("copy",))])
    summary = summarize_seeds(cohort)
    for s, seed in enumerate(cohort.seeds):
        expected = compute_metrics(ours.y_true, ours.y_prob[0, s], ours.thresholds[0, s], "AB")
        per_seed = summary["ours"]["per_seed"][str(seed)]
        assert per_seed == {name: expected[name] for name in PRIMARY_METRICS}

    intervals = paired_bootstrap(cohort, "ours", n_boot=60, seed=3)
    assert intervals == paired_bootstrap(cohort, "ours", n_boot=60, seed=3)
    assert intervals.keys() == {"other", "copy"}
    for metric in PRIMARY_METRICS:
        same, worse = intervals["copy"][metric], intervals["other"][metric]
        assert (same["point"], same["lo"], same["hi"]) == (0, 0, 0)
        gap = summary["ours"]["mean"][metric] - summary["other"]["mean"][metric]
        assert worse["point"] == pytest.approx(gap)
        assert 0 < worse["lo"] < worse["point"] < worse["hi"] and worse["n_effective"] == 60
