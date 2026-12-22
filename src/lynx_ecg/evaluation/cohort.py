"""Predictions of several models and seeds on the same exams, saved in one NPZ."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from lynx_ecg.files import staged_artifact


@dataclass(frozen=True)
class Cohort:
    """``y_prob`` is ``[models, seeds, exams, classes]``, ``thresholds`` is without the exams."""

    dataset: str
    ids: np.ndarray
    labels: tuple[str, ...]
    y_true: np.ndarray
    models: tuple[str, ...]
    seeds: tuple[int, ...]
    y_prob: np.ndarray
    thresholds: np.ndarray
    kinds: tuple[str, ...]

    def __post_init__(self) -> None:
        shape = (len(self.models), len(self.seeds), len(self.ids), len(self.labels))
        shapes = {
            "y_true": (self.y_true, shape[2:]),
            "y_prob": (self.y_prob, shape),
            "thresholds": (self.thresholds, (*shape[:2], shape[3])),
        }
        for name, (values, expected) in shapes.items():
            if values.shape != expected or not values.size:
                raise ValueError(f"{name} must have shape {expected}, got {values.shape}")
            if not ((values >= 0) & (values <= 1)).all():
                raise ValueError(f"{name} must be from 0 to 1")
        if not np.isin(self.y_true, (0, 1)).all():
            raise ValueError("y_true must be 0 or 1")
        for name in ("ids", "labels", "models", "seeds"):
            values = list(getattr(self, name))
            if len(set(values)) != len(values) or "" in values:
                raise ValueError(f"{name} has an empty or repeated value")
        if len(self.kinds) != len(self.models):
            raise ValueError("kinds must have one value per model")

    @classmethod
    def read(cls, path: Path) -> Cohort:
        with np.load(path, allow_pickle=False) as archive:
            metadata = json.loads(str(archive["metadata_json"]))
            models, seeds = archive["models"].tolist(), archive["seeds"].tolist()
            sources = metadata["sources"]
            pairs = [(source["model"], source["seed"]) for source in sources]
            if pairs != [(model, seed) for model in models for seed in seeds]:
                raise ValueError(f"{path}: the sources do not match the models and seeds")
            return cls(
                dataset=metadata["dataset"],
                ids=archive["ids"],
                labels=tuple(archive["labels"].tolist()),
                y_true=archive["y_true"],
                models=tuple(models),
                seeds=tuple(seeds),
                y_prob=archive["y_prob"],
                thresholds=archive["thresholds"],
                kinds=tuple(source["kind"] for source in sources[:: len(seeds)]),
            )

    def write(self, path: Path, *, overwrite: bool = False) -> None:
        sources = [
            {"kind": kind, "model": model, "seed": seed}
            for model, kind in zip(self.models, self.kinds, strict=True)
            for seed in self.seeds
        ]
        metadata = {
            "dataset": self.dataset,
            "models": self.models,
            "seeds": self.seeds,
            "sources": sources,
        }
        with staged_artifact(path, overwrite=overwrite) as staged, staged.open("wb") as stream:
            np.savez_compressed(
                stream,
                ids=self.ids.astype(str),
                labels=np.asarray(self.labels),
                y_true=self.y_true.astype(np.uint8),
                models=np.asarray(self.models),
                seeds=np.asarray(self.seeds, dtype=np.int64),
                y_prob=self.y_prob.astype(np.float64),
                thresholds=self.thresholds.astype(np.float64),
                metadata_json=json.dumps(metadata, separators=(",", ":"), ensure_ascii=False),
            )


def combine_cohorts(cohorts: Sequence[Cohort]) -> Cohort:
    """Put the models of several cohorts together. Everything else must be the same in all."""
    first = cohorts[0]
    for cohort in cohorts[1:]:
        for name in ("dataset", "labels", "seeds", "ids", "y_true"):
            if not np.array_equal(getattr(cohort, name), getattr(first, name)):
                raise ValueError(
                    f"the cohorts of {first.models} and {cohort.models} differ: {name}"
                )
    return Cohort(
        dataset=first.dataset,
        ids=first.ids,
        labels=first.labels,
        y_true=first.y_true,
        models=tuple(model for cohort in cohorts for model in cohort.models),
        seeds=first.seeds,
        y_prob=np.concatenate([cohort.y_prob for cohort in cohorts]),
        thresholds=np.concatenate([cohort.thresholds for cohort in cohorts]),
        kinds=tuple(kind for cohort in cohorts for kind in cohort.kinds),
    )
