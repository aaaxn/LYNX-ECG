"""Compares models on the same exams: metrics per seed and paired bootstrap intervals."""

from __future__ import annotations

import numpy as np

from lynx_ecg.evaluation.cohort import Cohort
from lynx_ecg.evaluation.metrics import PRIMARY_METRICS, class_metrics, macro_mean


def seed_metrics(cohort: Cohort, exams: np.ndarray | None = None) -> np.ndarray:
    """The primary metrics of each model and seed, ``[models, seeds, metrics]``."""
    chosen = slice(None) if exams is None else exams
    labels = cohort.y_true[chosen]
    out = np.empty((len(cohort.models), len(cohort.seeds), len(PRIMARY_METRICS)))
    for model, seed in np.ndindex(out.shape[:2]):
        metrics = class_metrics(
            labels, cohort.y_prob[model, seed][chosen], cohort.thresholds[model, seed]
        )
        out[model, seed] = [macro_mean(metrics[m.removesuffix("/macro")]) for m in PRIMARY_METRICS]
    return out


def summarize_seeds(cohort: Cohort) -> dict[str, dict[str, dict]]:
    """The metrics of each model: every seed, their mean and their sample standard deviation."""

    def named(values: np.ndarray) -> dict[str, float]:
        return dict(zip(PRIMARY_METRICS, values.tolist(), strict=True))

    ddof = int(len(cohort.seeds) > 1)
    return {
        model: {
            "per_seed": {str(s): named(row) for s, row in zip(cohort.seeds, rows, strict=True)},
            "mean": named(rows.mean(axis=0)),
            "sample_sd": named(rows.std(axis=0, ddof=ddof)),
        }
        for model, rows in zip(cohort.models, seed_metrics(cohort), strict=True)
    }


def paired_bootstrap(
    cohort: Cohort, reference: str, *, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0
) -> dict[str, dict[str, dict[str, float]]]:
    """Intervals of the reference model minus each other one, from resamples of the exams.

    Every resample scores all models and seeds on the same exams, and averages over the seeds.
    """
    at = cohort.models.index(reference)

    def differences(exams: np.ndarray | None) -> np.ndarray:
        means = seed_metrics(cohort, exams).mean(axis=1)
        return means[at] - means

    rng, n = np.random.default_rng(seed), len(cohort.ids)
    point = differences(None)
    samples = np.stack([differences(rng.integers(0, n, size=n)) for _ in range(n_boot)])
    quantiles = [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)]
    intervals: dict[str, dict[str, dict[str, float]]] = {}
    for m, model in enumerate(cohort.models):
        if model == reference:
            continue
        intervals[model] = {}
        for k, metric in enumerate(PRIMARY_METRICS):
            defined = samples[np.isfinite(samples[:, m, k]), m, k]
            low, high = np.percentile(defined, quantiles) if defined.size else (np.nan, np.nan)
            intervals[model][metric] = {
                "point": float(point[m, k]),
                "lo": float(low),
                "hi": float(high),
                "n_effective": defined.size,
            }
    return intervals
