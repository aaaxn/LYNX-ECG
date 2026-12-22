"""Summarise per-(exam, seed) explanation records with exam-level bootstrap intervals."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from dataclasses import asdict
from functools import partial
from typing import Any

import numpy as np

from lynx_ecg.explain.regions import EXPECTED_REGION, REGION_ORDER
from lynx_ecg.explain.stats import crossing_bpm, exam_bootstrap_ci, regional_verdict_summary

SEQUENCE_EDITS = ("shuffled", "template", "template_rr", "equalize_rr")
RATE_EDITS = ("uniform_rate", "interval_preserving_rate")
# Class: whether its calls rise with the heart rate, and the rates its threshold must lie in.
RATE_CLASSES = {"SB": (False, (40.0, 80.0)), "ST": (True, (80.0, 120.0))}
PATHWAY_GROUPS = ("readout_branches", "pathways", "rhythm_swaps")
LEAD_METRICS = (
    "spearman_rho",
    "top1_match",
    "top3_overlap",
    "deletion_auc_attn",
    "deletion_auc_shapley",
    "deletion_auc_random",
    "insertion_auc_attn",
    "insertion_auc_shapley",
    "insertion_auc_random",
)
REGIONAL_METRICS = (
    "mass_leader_agrees",
    "lift_leader_agrees",
    "spearman_rho_mass",
    "spearman_rho_lift",
)
Path = tuple[str, ...]
Cell = Callable[[dict[str, Any]], float | None]


def rate_key(kind: str, bpm: float) -> str:
    return f"{kind}_{bpm:g}bpm"


def mean_of(values: Sequence[float | None]) -> float | None:
    found = [float(v) for v in values if v is not None]
    return float(np.mean(found)) if found else None


def _get(record: Any, path: Path) -> Any:
    for key in path:
        if not isinstance(record, dict) or key not in record:
            return None
        record = record[key]
    return record


def _field(path: Path, *required: Path) -> Cell:
    """The field at ``path`` of a record, only where every ``required`` field is true."""
    return lambda r: _get(r, path) if all(_get(r, need) for need in required) else None


def _place(tree: dict[str, Any], path: Path, value: Any) -> None:
    for key in path[:-1]:
        tree = tree.setdefault(key, {})
    tree[path[-1]] = value


def _class_means(cname: str, records: Sequence[dict]) -> Iterator[tuple[Path, Path, list[Path]]]:
    """Averages over the exams with ``cname``: summary place, record field, required fields."""
    called = ("called", cname)
    for edit in SEQUENCE_EDITS:
        place = ("rhythm", "sequence_retention", cname, edit)
        yield place, ("rhythm", edit, "called", cname), [called, ("rhythm", edit, "feasible")]
    sufficient = ("lead_shapley", "single_lead_sufficient", cname)
    yield ("lead_single_lead_sufficiency", cname), sufficient, [called]
    for group in PATHWAY_GROUPS:
        for name in _get(records[0], ("pathways", group)) or ():
            yield ("pathways", group, name, cname), ("pathways", group, name, cname), []


def _rate_curve(calls: np.ndarray) -> list[float | None]:
    finite = np.isfinite(calls)
    hits = np.where(finite, calls, 0.0).sum(axis=(0, 1))
    return [float(n / d) if d else None for n, d in zip(hits, finite.sum(axis=(0, 1)), strict=True)]


class Aggregator:
    """Lay one value per record out as ``[exam, seed]`` and bootstrap it over exams."""

    def __init__(
        self,
        records: Sequence[dict[str, Any]],
        *,
        rate_bpms: Sequence[float],
        include_negatives: bool,
        n_resamples: int,
        seed: int,
    ) -> None:
        self.records = records
        self.rate_bpms = tuple(rate_bpms)
        self.include_negatives = include_negatives
        self.n_resamples = n_resamples
        self.seed = seed
        self.exams: dict[str, dict[int, dict[str, Any]]] = {}
        for record in records:
            self.exams.setdefault(record["exam_id"], {})[record["seed_index"]] = record
        self.n_seeds = 1 + max(record["seed_index"] for record in records)
        self.class_names = list(records[0]["logits"])
        seen = {c for record in records for c in record["positive_classes"]}
        self.positive_classes = [c for c in self.class_names if c in seen]

    def matrix(self, cell: Cell, cname: str | None = None, positive: bool = True) -> np.ndarray:
        """``[E, S]`` of ``cell``; with ``cname``, only exams that have (or lack) that label."""
        rows = []
        for per_seed in self.exams.values():
            labels = next(iter(per_seed.values()))["positive_classes"]
            if cname is not None and (cname in labels) != positive:
                continue
            row = np.full(self.n_seeds, np.nan)
            for s, record in per_seed.items():
                value = cell(record)
                row[s] = np.nan if value is None else float(value)
            rows.append(row)
        return np.asarray(rows, dtype=np.float64).reshape(-1, self.n_seeds)

    def ci(self, cell: Cell, cname: str | None = None) -> dict[str, Any] | None:
        matrix = self.matrix(cell, cname)
        if matrix.size == 0:
            return None
        return asdict(exam_bootstrap_ci(matrix, n_resamples=self.n_resamples, seed=self.seed))

    def summary(self, analyses: Sequence[str]) -> dict[str, Any]:
        out: dict[str, Any] = {
            "n_exams": len(self.exams),
            "n_seeds": self.n_seeds,
            "unit": "exam bootstrap",
        }
        if "region_shapley" in analyses:
            out["regional"] = self.regional()
        if "rhythm" in analyses:
            crossings = self.rate_crossings()
            out["rhythm"] = {"sequence_retention": {}, "rate_crossings": crossings}
        if "lead_shapley" in analyses:
            out["lead_single_lead_sufficiency"] = {}
        if "faithfulness" in analyses:
            out["faithfulness"] = self.faithfulness()
        if "pathways" in analyses:
            found = self.records[0]["pathways"]
            out["pathways"] = {g: {name: {} for name in found[g]} for g in PATHWAY_GROUPS}
        for cname in self.positive_classes:
            for place, field, required in _class_means(cname, self.records):
                if place[0] in out:
                    _place(out, place, self.ci(_field(field, *required), cname))
        return out

    def regional(self) -> dict[str, Any]:
        groups: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
        empty_counts: dict[tuple[str, str, str], dict[str, int]] = {}
        for record in self.records:
            for variant, games in record["region_shapley"].items():
                for cname, entry in games.items():
                    role = entry["role"]
                    if role == "fallback" or cname not in EXPECTED_REGION:
                        continue
                    key = (variant, cname, role)
                    empty = entry.get("empty_regions") or [
                        r
                        for r in REGION_ORDER
                        if "states" in entry and entry["states"][r]["removed_nodes"] == 0
                    ]
                    counts = empty_counts.setdefault(key, dict.fromkeys(REGION_ORDER, 0))
                    for region in empty:
                        counts[region] += 1
                    groups.setdefault(key, []).append(
                        {
                            "exam_id": record["exam_id"],
                            "correct": entry["called"] == (role == "positive"),
                            "contributions": None if empty else entry.get("contributions_logit"),
                        }
                    )
        out: dict[str, Any] = {}
        for key in sorted(groups):
            variant, cname, role = key
            verdicts = regional_verdict_summary(
                groups[key],
                expected_region=EXPECTED_REGION[cname],
                rule_out=role == "negative",
                n_seeds=self.n_seeds,
            )
            verdicts["empty_region_counts"] = empty_counts[key]
            _place(out, key, verdicts)
        return out

    def crossing(self, cname: str, kind: str, positive: bool) -> dict[str, Any]:
        bpms = self.rate_bpms
        rising, window = RATE_CLASSES[cname]
        edits = [("rhythm", rate_key(kind, b)) for b in bpms]
        calls = np.stack(
            [
                self.matrix(_field((*edit, "called", cname), (*edit, "feasible")), cname, positive)
                for edit in edits
            ],
            axis=-1,
        )
        rates = np.asarray(bpms, dtype=np.float64)
        inside = (rates >= window[0]) & (rates <= window[1])
        # The curve uses crossing_bpm's cohort: finite at every rate of the window.
        complete = np.isfinite(calls[:, :, inside]).all(axis=2) & (inside.sum() >= 2)
        entry: dict[str, Any] = {
            "direction": "rising" if rising else "falling",
            "bpms": list(bpms),
            "window": list(window),
            "n_exams": len(calls),
            "n_complete_exams": int(complete.any(axis=1).sum()),
            "n_feasible_by_bpm": [
                int(np.isfinite(calls[:, :, i]).any(axis=1).sum()) for i in range(len(bpms))
            ],
            "curve": None,
            "curve_marginal": None,
            "crossing": None,
        }
        if np.isfinite(calls).any():
            entry["curve_marginal"] = _rate_curve(calls)
            if complete.any():
                entry["curve"] = _rate_curve(np.where(complete[:, :, None], calls, np.nan))
            found = crossing_bpm(
                bpms,
                calls,
                rising=rising,
                window=window,
                n_resamples=self.n_resamples,
                seed=self.seed,
            )
            entry["crossing"] = None if found is None else asdict(found)
        return entry

    def rate_crossings(self) -> dict[str, Any]:
        cohorts = ("positive", "negative") if self.include_negatives else ("positive",)
        return {
            c: {
                cohort: {kind: self.crossing(c, kind, cohort == "positive") for kind in RATE_EDITS}
                for cohort in cohorts
            }
            for c in RATE_CLASSES
            if c in self.class_names
        }

    def faithfulness(self) -> dict[str, Any]:
        def over_classes(metric: str, entries: Callable[[dict], Sequence[dict]]) -> Cell:
            """The mean of ``metric`` over the classes that a record scored."""
            return lambda r: mean_of([e.get(metric) for e in entries(r)])

        def lead(key: str) -> dict[str, Any]:
            def entries(r: dict) -> list[dict]:
                return list(r["faithfulness"].get(key, {}).values())

            return {m: self.ci(over_classes(m, entries)) for m in LEAD_METRICS}

        def regional_entries(variant: str, scorer: str, role: str, r: dict) -> list[dict]:
            per_class = r["faithfulness"]["regional"].get(variant, {}).values()
            return [s[scorer] for s in per_class if scorer in s and s[scorer]["role"] == role]

        found = sorted(
            {
                (variant, scorer, entry["role"])
                for record in self.records
                for variant, per_class in record["faithfulness"]["regional"].items()
                for scorers in per_class.values()
                for scorer, entry in scorers.items()
                if entry["role"] != "fallback"
            }
        )
        out: dict[str, Any] = {"lead": lead("lead"), "regional": {}}
        for group in found:
            entries = partial(regional_entries, *group)
            means = {m: self.ci(over_classes(m, entries)) for m in REGIONAL_METRICS}
            _place(out["regional"], group, means)
        if any("lead_transformer" in record["faithfulness"] for record in self.records):
            out["lead_transformer"] = lead("lead_transformer")
        return out


def run_statistics(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Counts and worst or mean numerical errors over all records."""
    leads = [r["lead_shapley"] for r in records if "lead_shapley" in r]
    delineations = list({r["exam_id"]: r["delineation"] for r in records}.values())

    def mean_gap(analysis: str, *nested: str) -> float | None:
        entries = [e for r in records for e in r.get(analysis, {}).values()]
        return mean_of([_get(e, (*nested, "completeness_gap")) for e in entries])

    return {
        "n_exams": len(delineations),
        "n_delineation_failures": sum("error" in d for d in delineations),
        "n_delineator_error_beats": sum(d.get("delineator_error_beats", 0) for d in delineations),
        "n_incomplete_delineation_exams": sum(
            d.get("complete_fraction") == 0.0 for d in delineations
        ),
        "max_timeline_logit_parity": max(r["timeline_logit_parity"] for r in records),
        "max_lead_factorization_gap": max((ls["factorization_gap"] for ls in leads), default=None),
        "lead_factorization_exams_checked": len(leads),
        "lead_factorization_coalitions_checked": sum(
            ls["n_factorization_coalitions"] for ls in leads
        ),
        "mean_ig_completeness_gap": mean_gap("ig"),
        "mean_ig_feature_median_completeness_gap": mean_gap("ig", "feature_median"),
        "mean_node_time_completeness_gap": mean_gap("node_time"),
    }
