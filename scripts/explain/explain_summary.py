"""Tables of the LYNX v2/v3 explanation audit over the seeds.

Reads the ``explain_audit.py`` reports (``seed<S>.json`` and
``random_seed<S>.json``, merged across ``--audit-dirs`` by exam) and the
``ig_region_lift.py`` reports, and writes one Markdown file. Every cell that
pools seeds gives the mean of the per-seed values and their range over the
seeds. Calls use each checkpoint's val-tuned thresholds.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from collections.abc import Callable, Sequence
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from training.metrics import positive_calls

LEADS = ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")
CONDUCTION = {"1dAVb": "pr", "RBBB": "qrs", "LBBB": "qrs"}
DESCRIPTOR = {
    "1dAVb": "pr_ms",
    "RBBB": "qrs_ms",
    "LBBB": "qrs_ms",
    "SB": "hr_bpm",
    "ST": "hr_bpm",
    "AF": "rr_nrmssd",
}
SEQUENCE_EDITS = ("shuffled", "template", "template_rr", "rr_regularized", "rr_irregularized")
VERSIONS = ("", "graph_only:", "timing_only:")
VERSION_NAMES = ("consistent", "graph only", "timing only")


def read_dir(d: Path, prefix: str) -> list[dict]:
    """One report per seed from ``d``; the shards of one seed are joined in exam order."""
    by_seed: dict[int, dict] = {}
    for path in sorted(d.glob(f"{prefix}*.json")):
        report = json.loads(path.read_text())
        base = by_seed.setdefault(report["seed"], report)
        if base is not report:
            if base["checkpoint_path"] != report["checkpoint_path"]:
                raise SystemExit(f"seed {report['seed']}: shards from two checkpoints")
            base["exams"] = sorted(base["exams"] + report["exams"], key=lambda e: e["exam_index"])
    return list(by_seed.values())


def load(dirs: list[Path], prefix: str) -> list[dict]:
    """Reports of one kind, one per seed, with exam records merged across ``dirs``."""
    by_seed: dict[int, dict] = {}
    for d in dirs:
        for report in read_dir(d, prefix):
            seed = report["seed"]
            if seed not in by_seed:
                by_seed[seed] = report
                continue
            base = by_seed[seed]
            if base["checkpoint_path"] != report["checkpoint_path"]:
                raise SystemExit(f"seed {seed}: reports from two checkpoints")
            for a, b in zip(base["exams"], report["exams"], strict=True):
                if a["exam_index"] != b["exam_index"]:
                    raise SystemExit("reports cover different exams")
                meta = {**a.get("meta", {}), **b.get("meta", {})}
                ood = {**a.get("ood", {}), **b.get("ood", {})}
                a.update(b)
                a["meta"] = meta
                if ood:
                    a["ood"] = ood
    return [by_seed[s] for s in sorted(by_seed)]


def spread(values: list[float], digits: int = 2) -> str:
    v = np.asarray([x for x in values if x is not None and np.isfinite(x)], dtype=float)
    if v.size == 0:
        return "n/a"
    if v.size == 1:
        return f"{v[0]:.{digits}f}"
    return f"{v.mean():.{digits}f} ({v.min():.{digits}f} to {v.max():.{digits}f})"


def table(header: list[str], rows: list[list]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(out)


def labels_of(report: dict) -> np.ndarray:
    return np.array([e["labels"] for e in report["exams"]])


def intact(report: dict) -> np.ndarray:
    return np.array([e["intact_logits"] for e in report["exams"]])


def calls(report: dict, logits: np.ndarray) -> np.ndarray:
    return positive_calls(logits, np.asarray(report["decision_thresholds"]))


def block_logits(report: dict, block: str, key: str) -> np.ndarray:
    """``[E, C]`` logits of one item; NaN where the exam lacks it."""
    out = np.full((len(report["exams"]), len(report["class_order"])), np.nan)
    for i, e in enumerate(report["exams"]):
        row = e.get(block, {}).get(key)
        if row is not None:
            out[i] = row
    return out


def variant_keys(r: dict, prefix: str, edit: str) -> list[str]:
    """Intervention keys of one edit and version; random edits have one key per draw."""
    out = []
    for k in r["exams"][0].get("interventions", {}):
        if not k.startswith(prefix) or (not prefix and ":" in k):
            continue
        rest = k[len(prefix) :]
        if rest == edit or (rest.startswith(edit + "_") and rest[len(edit) + 1 :].isdigit()):
            out.append(k)
    return out


def per_seed(reports: list[dict], fn: Callable[[dict], float], digits: int = 2) -> str:
    return spread([fn(r) for r in reports], digits)


def correct_calls(r: dict, c: int) -> np.ndarray:
    return calls(r, intact(r))[:, c] & (labels_of(r)[:, c] == 1)


def _negatives(r: dict, c: int) -> np.ndarray:
    return ~calls(r, intact(r))[:, c] & (labels_of(r)[:, c] == 0)


def _call_share(r: dict, c: int, logits: np.ndarray, cohort: np.ndarray) -> float:
    return float(calls(r, logits)[cohort, c].mean()) if cohort.any() else np.nan


def kept_share(r: dict, c: int, logits: np.ndarray) -> float:
    """Share of the label-positive exams called positive intact that stay called."""
    return _call_share(r, c, logits, correct_calls(r, c) & np.isfinite(logits[:, c]))


def induced_share(r: dict, c: int, logits: np.ndarray) -> float:
    """Share of the label-negative exams called negative intact that become called."""
    return _call_share(r, c, logits, _negatives(r, c) & np.isfinite(logits[:, c]))


def crossing(targets: np.ndarray, logit: np.ndarray, threshold_logit: float, rising: bool) -> float:
    """First target (linear in the logit) at which the call turns on, scanning in
    the direction where it should; NaN if it never turns on or is on from the start."""
    order = np.argsort(targets) if rising else np.argsort(targets)[::-1]
    t, y = targets[order], logit[order]
    ok = np.isfinite(y)
    t, y = t[ok], y[ok]
    above = y >= threshold_logit
    if t.size < 2 or above[0] or not above.any():
        return np.nan
    k = int(np.argmax(above))
    y0, y1 = y[k - 1], y[k]
    return float(t[k - 1] + (threshold_logit - y0) / (y1 - y0) * (t[k] - t[k - 1]))


def logit_threshold(r: dict, c: int) -> float:
    p = r["decision_thresholds"][c]
    return float(np.log(p / (1 - p)))


def sweep_boundary(
    r: dict,
    c: int,
    block: str,
    names: list[str],
    targets: list[float],
    rising: bool,
    cohort: np.ndarray,
) -> np.ndarray:
    """Per exam of ``cohort`` with at least one feasible target, the target at which the
    call of class ``c`` turns on."""
    curves = np.stack([block_logits(r, block, n)[:, c] for n in names], axis=1)
    return _boundaries(curves, cohort, targets, logit_threshold(r, c), rising)


def _boundaries(
    curves: np.ndarray, cohort: np.ndarray, targets: list[float], threshold: float, rising: bool
) -> np.ndarray:
    feasible = cohort & np.isfinite(curves).any(axis=1)
    x = np.asarray(targets, float)
    return np.array([crossing(x, curves[i], threshold, rising) for i in np.flatnonzero(feasible)])


def median_or_nan(v: np.ndarray) -> float:
    v = v[np.isfinite(v)]
    return float(np.median(v)) if v.size else np.nan


def _sweep_cells(boundaries: list[np.ndarray], digits: int) -> tuple[str, str]:
    return (
        spread([median_or_nan(b) for b in boundaries], digits),
        spread([float(np.isfinite(b).mean()) for b in boundaries]),
    )


def ig_section(ig_dir: Path) -> str:
    lines = ["## Paper analysis 1: regional IG lift (and Exp F, random weights)\n"]
    rows = []
    for baseline in ("zero", "median"):
        for weights in ("trained", "random"):
            reports = [
                json.loads(p.read_text())
                for p in sorted(ig_dir.glob(f"{weights}_s*_{baseline}.json"))
            ]
            if not reports:
                continue
            for cls in reports[0]["results"]:
                res = [r["results"][cls] for r in reports]
                rows.append(
                    [
                        cls,
                        baseline,
                        weights,
                        len(reports),
                        res[0]["n_positives"],
                        spread([x["ig_in_region"]["median"] for x in res]),
                        spread([x["ig_decoy_region"]["median"] for x in res]),
                        spread([x["random_in_region"]["median"] for x in res]),
                        spread([x["attn_in_region"]["median"] for x in res]),
                    ]
                )
    lines.append(
        "Median lift per seed; cells give the mean over seeds (range). Expected region: "
        "PR window for 1dAVb, QRS window for RBBB and LBBB; decoy: the other window.\n"
    )
    lines.append(
        table(
            [
                "Class",
                "Baseline",
                "Weights",
                "Seeds",
                "Positives",
                "Expected lift",
                "Decoy lift",
                "Random lift",
                "Beat-gate lift",
            ],
            rows,
        )
    )
    return "\n".join(lines)


def region_section(reports: list[dict], random: list[dict]) -> str:
    classes = reports[0]["class_order"]
    lines = [
        "## Paper analysis 2: PR-QRS-T deletion game, same-size deletions, readout-only removal\n"
    ]
    controls = ("contiguous", "random", "readout_only")
    rows = []
    for name, region in CONDUCTION.items():
        c = classes.index(name)
        keys = [f"{k}:{region}" for k in controls]
        all_drops, correct_drops = [], []
        lead_share, n_correct, n_all, sh = [], [], [], []
        for r in reports:
            lab = labels_of(r)[:, c] == 1
            called = calls(r, intact(r))[:, c]
            led = correct = 0
            drops, kept, s = [], [], []
            for i, e in enumerate(r["exams"]):
                if not lab[i] or "regions" not in e:
                    continue
                game = e["regions"]["beat_complete"]
                shap = game["shapley_logit"][c]
                ctrl = e.get("region_controls", {})
                base = e["intact_logits"][c]
                deleted = game["state_logits"].get(region)
                if deleted is not None and all(k in ctrl for k in keys):
                    values = [base - deleted[c], *[base - ctrl[k][c] for k in keys]]
                    drops.append(values)
                    if called[i]:
                        kept.append(values)
                if shap is None:
                    continue
                s.append(shap[region])
                if called[i]:
                    correct += 1
                    led += max(("pr", "qrs", "t"), key=lambda g: shap[g]) == region
            lead_share.append(led / correct if correct else np.nan)
            n_correct.append(correct)
            n_all.append(len(drops))
            sh.append(np.median(s) if s else np.nan)
            if drops:
                all_drops.append(np.median(drops, axis=0))
            if kept:
                correct_drops.append(np.median(kept, axis=0))
        rand_share = []
        for r in random:
            lab = labels_of(r)[:, c] == 1
            led = total = 0
            for i, e in enumerate(r["exams"]):
                shap = (
                    e.get("regions", {})
                    .get("beat_complete", {})
                    .get("shapley_logit", [None] * 6)[c]
                )
                if lab[i] and shap is not None:
                    total += 1
                    led += max(("pr", "qrs", "t"), key=lambda g: shap[g]) == region
            rand_share.append(led / total if total else np.nan)
        for label, count, share, expected, medians, control in (
            ("all label positives", n_all, "", spread(sh), all_drops, spread(rand_share)),
            ("correct calls", n_correct, spread(lead_share), "", correct_drops, ""),
        ):
            cells = [spread([v[i] for v in medians]) for i in range(1 + len(controls))]
            rows.append(
                [name, region.upper(), label, spread(count, 0), share, expected, *cells, control]
            )
    lines.append(
        "Beat-complete availability rule. Each class has two rows: all label-positive exams, and the "
        "label-positive exams the model calls positive (correct calls). 'Led by expected' (correct "
        "calls) is the share whose largest Shapley value is the expected region; 'Expected Shapley' is "
        "its median over all label positives. Drops are intact minus edited logit, median over the "
        "row's exams. Same-size deletions remove, in each beat, as many nodes as the region holds "
        "there: 'contiguous' a run of consecutive nodes outside the region (the longest run outside "
        "it where no run of that length fits), 'scattered' nodes drawn at random from the whole beat. "
        "'Readout only' keeps the region's nodes in the graph and removes them from the windowed pools "
        "of the regional readout. The last column is the led-by share of the random-weight model on "
        "all label positives with a complete game.\n"
    )
    lines.append(
        table(
            [
                "Class",
                "Expected",
                "Exams",
                "N",
                "Led by expected",
                "Expected Shapley",
                "Drop, region deleted",
                "Drop, contiguous same-size",
                "Drop, scattered same-size",
                "Drop, readout only",
                "Led by expected, random weights",
            ],
            rows,
        )
    )
    return "\n".join(lines)


def lead_section(reports: list[dict], random: list[dict], rng: np.random.Generator) -> str:
    classes = reports[0]["class_order"]
    lines = [
        "## Paper analysis 4 and Exp A: exact 12-lead Shapley values against the class-query attention\n"
    ]
    rows = []
    seeds = [(r, True) for r in reports] + [(r, False) for r in random]
    for c, name in enumerate(classes):
        eff = max(
            e["leads"]["efficiency_error"] for r in reports for e in r["exams"] if "leads" in e
        )
        tops: Counter[int] = Counter()
        rho, rho_perm, rho_rand, top1 = [], [], [], []
        alone_best: list[tuple[int, float]] = []
        loo_worst: list[float] = []
        for r, trained in seeds:
            lab = labels_of(r)[:, c] == 1
            phi = np.array([e["leads"]["shapley_logit"] for e in r["exams"]])[lab, :, c]
            att = np.array([e["leads"]["attention"] for e in r["exams"]])[lab, c, :]
            if trained:
                tops.update(np.argsort(-np.nanmean(phi, axis=0))[:3])
            rs, rp, t1 = [], [], []
            for p, a in zip(phi, att, strict=True):
                ok = np.isfinite(p)
                if ok.sum() < 3:
                    continue
                rs.append(spearmanr(p[ok], a[ok]).statistic)
                if trained:
                    rp.append(spearmanr(p[ok], rng.permutation(a[ok])).statistic)
                    t1.append(
                        np.argmax(np.where(ok, p, -np.inf)) == np.argmax(np.where(ok, a, -np.inf))
                    )
            if not trained:
                rho_rand.append(np.median(rs))
                continue
            rho.append(np.median(rs))
            rho_perm.append(np.median(rp))
            top1.append(np.mean(t1))
            correct = lab & calls(r, intact(r))[:, c]
            thr = np.asarray(r["decision_thresholds"])[c]
            alone = np.array([e["leads"]["lead_alone_logits"] for e in r["exams"]])[correct, :, c]
            loo = np.array([e["leads"]["leave_one_out_logits"] for e in r["exams"]])[correct, :, c]
            if correct.any():
                kept = np.where(np.isfinite(alone), positive_calls(alone, thr), np.nan)
                lost = np.where(np.isfinite(loo), ~positive_calls(loo, thr), np.nan)
                kept_alone, lost_loo = np.nanmean(kept, axis=0), np.nanmean(lost, axis=0)
                best = int(np.nanargmax(kept_alone))
                alone_best.append((best, float(kept_alone[best])))
                loo_worst.append(float(np.nanmax(lost_loo)))
        top = ", ".join(f"{LEADS[k]} ({v}/{len(reports)})" for k, v in tops.most_common(5))
        rows.append(
            [
                name,
                int(labels_of(reports[0])[:, c].sum()),
                top,
                ", ".join(sorted({LEADS[b] for b, _ in alone_best}))
                + f": {spread([v for _, v in alone_best])}",
                spread(loo_worst),
                spread(rho),
                spread(rho_perm),
                spread(rho_rand),
                spread(top1),
                f"{eff:.1e}",
            ]
        )
    lines.append(
        "Label-positive exams. 'Top leads' lists the leads among the three with the largest mean "
        "Shapley value, with the number of seeds where each is in the top three. Spearman is between "
        "the Shapley values and the class query's attention weights of the present leads, median over "
        "exams. Controls: the attention weights permuted across leads, and the random-weight model. "
        "'Same top lead' is the share of exams where both rank the same lead first. The single-lead and leave-one-out columns are over the correctly called positives (the best lead of each seed is listed). The empty lead "
        "subset is the class-query pool's output for a pooled vector of zeros.\n"
    )
    lines.append(
        table(
            [
                "Class",
                "Positives",
                "Top leads (seeds in top 3)",
                "Best single lead: calls it keeps alone",
                "Most calls lost by leaving one lead out",
                "Spearman, attention vs Shapley",
                "Spearman, permuted control",
                "Spearman, random weights",
                "Same top lead",
                "Max efficiency error",
            ],
            rows,
        )
    )
    return "\n".join(lines)


def dissociation_section(reports: list[dict]) -> str:
    classes = reports[0]["class_order"]
    lines = [
        "## Paper analysis 3 and Exp B: beat-sequence edits, with the graph and the beat timing inputs edited apart\n"
    ]
    rows = []
    for c, name in enumerate(classes):
        for edit in SEQUENCE_EDITS:
            cells = []
            for prefix in VERSIONS:
                shares = []
                for r in reports:
                    keys = variant_keys(r, prefix, edit)
                    vals = [kept_share(r, c, block_logits(r, "interventions", k)) for k in keys]
                    shares.append(float(np.nanmean(vals)) if vals else np.nan)
                cells.append(spread(shares))
            rows.append([name, edit, *cells])
    lines.append(
        "Share of the label-positive exams called positive intact that stay called after the edit "
        "(mean over the random draws of shuffled and rr_irregularized). Consistent: every input from "
        "the edited timeline. Graph only: beat graphs edited, beat features and R-peak times stored. "
        "Timing only: the reverse. Edits act on interior beats; the first and last beat of each lead stay.\n"
    )
    lines.append(table(["Class", "Edit", *VERSION_NAMES], rows))
    rows = []
    af = classes.index("AF")
    for prefix, vname in zip(VERSIONS, VERSION_NAMES, strict=True):
        induced = []
        for r in reports:
            vals = [
                induced_share(r, af, block_logits(r, "interventions", k))
                for k in r["exams"][0].get("interventions", {})
                if k.startswith(f"{prefix}rr_irregularized")
            ]
            induced.append(float(np.nanmean(vals)))
        rows.append(["AF", "rr_irregularized (AF ratios)", vname, spread(induced, 3)])
    lines.append(
        "\nShare of the AF-negative exams called negative intact that the AF R-R ratios turn positive.\n"
    )
    lines.append(table(["Class", "Edit", "Version", "Induced"], rows))
    return "\n".join(lines)


def rate_section(reports: list[dict]) -> str:
    classes = reports[0]["class_order"]
    lines = [
        "## Paper analysis 3 (rate) and clinical boundary: the imposed heart rate at which SB and ST turn on\n"
    ]
    rows = []
    edits_ = (
        ("interventions", "rate_targets_bpm", "uniform", ""),
        ("interventions", "rate_targets_bpm", "uniform, gap rule applied", "gap_rule:"),
        ("diastolic", "diastolic_targets_bpm", "interval-preserving", ""),
    )
    for block, targets_key, edit_name, edit_prefix in edits_:
        targets = reports[0][targets_key]
        first = f"{edit_prefix}rate_{targets[0]}"
        if not any(first in e.get(block, {}) for e in reports[0]["exams"]):
            continue
        versions = (
            zip(VERSIONS, VERSION_NAMES, strict=True) if not edit_prefix else [("", "consistent")]
        )
        for prefix, vname in versions:
            for name, rising in (("SB", False), ("ST", True)):
                c = classes.index(name)
                keys = [f"{edit_prefix}{prefix}rate_{t}" for t in targets]
                boundaries = [
                    sweep_boundary(
                        r, c, block, keys, targets, rising, _negatives(r, c) & has_rate(r)
                    )
                    for r in reports
                ]
                rows.append([name, edit_name, vname, *_sweep_cells(boundaries, 1)])
    lines.append(
        "Exams negative for the class (label and intact call). For SB the sweep runs from fast to slow "
        "and for ST from slow to fast; the boundary is the first imposed rate at which the call turns on "
        "(linear in the logit between targets). Median over the exams whose call turns on; the share is "
        "of the cohort, the class-negative exams with a measured heart rate. The uniform edit scales "
        "every beat and gap (PR, QRS and QT with them); with the gap rule applied, slowed beats get "
        "the build's support nodes; the interval-preserving edit changes only the time outside P "
        "onset to T offset. Criteria: SB below 50 bpm (2018 ACC/AHA/HRS bradycardia guideline, SBC 2022; 60 bpm only as a second reference line); ST at 100 bpm or more. "
        "Interval-preserving targets above about 100 bpm are often infeasible and are missing.\n"
    )
    lines.append(
        table(["Class", "Rate change", "Version", "Boundary (bpm)", "Share that turns on"], rows)
    )
    return "\n".join(lines)


def _edit_effects(
    reports: list[dict], random: list[dict], c: int, block: str, key: str
) -> tuple[str, str, str]:
    """Calls kept on true positives, logit changes on all positives for both sets of weights."""

    def median_change_on_positives(r: dict, logits: np.ndarray) -> float:
        return float(np.nanmedian((logits - intact(r))[labels_of(r)[:, c] == 1, c]))

    kept, changes = [], []
    for r in reports:
        logits = block_logits(r, block, key)
        kept.append(kept_share(r, c, logits))
        changes.append(median_change_on_positives(r, logits))
    control = per_seed(random, lambda r: median_change_on_positives(r, block_logits(r, block, key)))
    return spread(kept), spread(changes), control


def segment_section(reports: list[dict], random: list[dict]) -> str:
    classes = reports[0]["class_order"]
    lines = ["## Exp D: within-beat duration against voltage, and the PR and QRS boundaries\n"]
    rows = []
    for name, region in CONDUCTION.items():
        c = classes.index(name)
        targets = reports[0][f"{region}_targets_ms"]
        for mode in ("fixed", "rebuild"):
            keys = [f"{region}_ms_{t}:{mode}" for t in targets]
            for label, cohort_name in enumerate(("label negative", "label positive")):
                cohorts = [labels_of(r)[:, c] == label for r in reports]
                boundaries = [
                    sweep_boundary(r, c, "segments", keys, targets, True, cohort)
                    for r, cohort in zip(reports, cohorts, strict=True)
                ]
                n = int(cohorts[0].sum())
                rows.append(
                    [name, region.upper(), mode, cohort_name, n, *_sweep_cells(boundaries, 0)]
                )
    lines.append(
        "Every delineated beat gets the same target duration (R peaks and R-R intervals kept). The "
        "boundary is the first target, from short to long, at which the call turns on (linear in the "
        "logit between targets), median over the exams whose call turns on; exams called positive at the "
        "shortest target count as never turning on. 'fixed': nodes and edges kept, only times change. "
        "'rebuild': the build's gap rule and visibility graph applied again. Durations are in the "
        "units of the Prominence delineation and are not read against the clinical criteria; the "
        "ruler section gives the boundaries on the scale of an external median-beat ruler.\n"
    )
    lines.append(
        table(
            [
                "Class",
                "Region",
                "Topology",
                "Cohort",
                "Exams",
                "Boundary (ms)",
                "Share that turns on",
            ],
            rows,
        )
    )

    rows = []
    for name, region in CONDUCTION.items():
        c = classes.index(name)
        short = 120 if region == "pr" else 90
        items = {
            f"{region.upper()} duration set to {short} ms": f"{region}_ms_{short}:fixed",
            f"{region.upper()} amplitude x0": f"{region}_amp0.0",
            f"{region.upper()} amplitude x0.5": f"{region}_amp0.5",
            f"{region.upper()} amplitude x-1": f"{region}_amp-1.0",
            f"{region.upper()} duration x0.5": f"{region}_x0.5:fixed",
            "T duration x0.5 (decoy)": "t_x0.5:fixed",
            "T duration x2 (decoy)": "t_x2.0:fixed",
            "T amplitude x0 (decoy)": "t_amp0.0",
        }
        for label, key in items.items():
            rows.append([name, label, *_edit_effects(reports, random, c, "segments", key)])
    lines.append(
        "\nDuration against voltage on the label-positive exams: share of the intact positive calls kept, "
        "and the median logit change; the last column is the logit change of the random-weight model.\n"
    )
    lines.append(
        table(["Class", "Edit", "Calls kept", "Logit change", "Logit change, random weights"], rows)
    )

    rows = []
    r0 = reports[0]
    for region, key in (("pr", "pr_targets_ms"), ("qrs", "qrs_targets_ms")):
        for t in r0[key]:
            m = [e["meta"]["segments"][f"{region}_ms_{t}"] for e in r0["exams"]]
            beats = np.array([e["meta"]["segments"]["edited_beats"][region] for e in r0["exams"]])
            diff = []
            for r in reports:
                a = block_logits(r, "segments", f"{region}_ms_{t}:fixed")
                b = block_logits(r, "segments", f"{region}_ms_{t}:rebuild")
                diff.append(float(np.nanmedian(np.abs(a - b).max(axis=1))))
            rows.append(
                [
                    region.upper(),
                    t,
                    f"{np.mean([x['changed_beats'] for x in m]) / max(beats.mean(), 1):.2f}",
                    f"{np.mean([x['inserted_nodes'] for x in m]):.0f}",
                    f"{np.mean([x['removed_edges'] for x in m]):.0f}",
                    f"{np.mean([x['added_edges'] for x in m]):.0f}",
                    f"{np.mean([x['unchanged_fraction'] for x in m]):.3f}",
                    spread(diff, 3),
                ]
            )
    lines.append(
        "\nWhat the rebuild changes, per exam (means over exams): the share of edited beats whose graph "
        "changes, inserted support nodes, visibility edges removed and added, the share of edited beats "
        "that kept their shape (no room), and the median over exams of the largest absolute logit "
        "difference between 'fixed' and 'rebuild'.\n"
    )
    lines.append(
        table(
            [
                "Region",
                "Target (ms)",
                "Beats changed",
                "Nodes inserted",
                "Edges removed",
                "Edges added",
                "Infeasible",
                "Logit gap fixed vs rebuild",
            ],
            rows,
        )
    )
    return "\n".join(lines)


def chord_section(reports: list[dict], random: list[dict]) -> str:
    classes = reports[0]["class_order"]
    lines = ["## Exp C: deleting visibility chords (edges that skip nodes)\n"]
    rows = []
    for name, region in CONDUCTION.items():
        c = classes.index(name)
        target, decoy = f"{region}_qrs", "qrs_t"
        for key in (target, f"random:{target}", decoy, f"random:{decoy}", "all_chords"):
            kept, change, control = _edit_effects(reports, random, c, "chords", key)
            rows.append([name, key, change, kept, control])
    e0 = reports[0]["exams"]
    counts = {
        k: np.mean([e["meta"]["chords"][f"{k}:edges"] for e in e0])
        for k in ("pr_qrs", "qrs_qrs", "qrs_t", "all")
    }
    total = np.mean([e["meta"]["chords"]["edges"] for e in e0])
    lines.append(
        "Label-positive exams. Median logit change (edited minus intact) and the share of intact "
        "positive calls kept; the random control deletes as many chords per beat drawn from the chords "
        "outside the target set; last column: random-weight model. Mean edges per exam: "
        + ", ".join(f"{k} {v:.0f}" for k, v in counts.items())
        + f", of {total:.0f}. Chords are counted on beats with all five landmarks.\n"
    )
    lines.append(
        table(
            ["Class", "Deleted", "Logit change", "Calls kept", "Logit change, random weights"], rows
        )
    )
    return "\n".join(lines)


def unit_section(reports: list[dict], random: list[dict], rng: np.random.Generator) -> str:
    classes = reports[0]["class_order"]
    lines = ["## Exp E: the 64 units of the class-query pool\n"]
    rows = []
    for c, name in enumerate(classes):
        desc = DESCRIPTOR[name]

        def stats(
            r: dict, trained: bool, c: int = c, desc: str = desc
        ) -> tuple[int, float, float, float]:
            x = np.array([e.get(desc) if e.get(desc) is not None else np.nan for e in r["exams"]])
            h = np.array([e["units"][c] for e in r["exams"]])
            w = np.asarray(r["class_weight"][c])
            contrib = h * w
            ok = np.isfinite(x)
            rho = np.array(
                [
                    spearmanr(contrib[ok, k], x[ok]).statistic
                    if np.std(contrib[ok, k]) > 0
                    else 0.0
                    for k in range(contrib.shape[1])
                ]
            )
            strength = np.abs(np.nan_to_num(rho))
            n_sel, peak = int((strength > 0.6).sum()), float(strength.max())
            if not trained:
                return n_sel, peak, np.nan, np.nan
            called = correct_calls(r, c)
            thr = logit_threshold(r, c)
            logit = contrib.sum(1) + r["class_bias"][c]
            rand = rng.choice(contrib.shape[1], size=5, replace=False)
            if not called.any():
                return n_sel, peak, np.nan, np.nan
            selected = contrib[called]
            top = np.argsort(-selected.mean(0))[:5]

            def lost(units: np.ndarray) -> float:
                return float((logit[called] - selected[:, units].sum(1) < thr).mean())

            return n_sel, peak, lost(top), lost(rand)

        tr = [stats(r, True) for r in reports]
        rd = [stats(r, False) for r in random]
        rows.append(
            [
                name,
                desc,
                spread([t[0] for t in tr], 1),
                spread([t[1] for t in tr]),
                spread([t[2] for t in tr]),
                spread([t[3] for t in tr]),
                spread([t[0] for t in rd], 1),
                spread([t[1] for t in rd]),
            ]
        )
    lines.append(
        "A unit's contribution to a class logit is its activation for that class times the class weight. "
        "Spearman over all exams against the class's measured descriptor (heart rate, median PR, median "
        "QRS from Prominence, normalized RMSSD of R-R). 'Calls lost' zeroes five units on the correctly "
        "called positives: the five with the largest mean contribution there, or five random units. "
        "Units are not aligned across seeds, so only counts are pooled.\n"
    )
    lines.append(
        table(
            [
                "Class",
                "Descriptor",
                "Units with abs rho > 0.6",
                "Max abs rho",
                "Calls lost, top-5 units",
                "Calls lost, 5 random units",
                "Units > 0.6, random weights",
                "Max abs rho, random weights",
            ],
            rows,
        )
    )
    return "\n".join(lines)


def ood_section(reports: list[dict], reference_dir: Path | None) -> str:
    """Lead-token distance of every scored item, on the scale of unedited val exams."""
    lines = ["## Common OOD scale: lead-token distance of every intervention\n"]
    if reference_dir is not None:
        held = [
            json.loads(p.read_text())["percentiles_5_25_50_75_95_99"]
            for p in sorted(reference_dir.glob("seed*_holdout.json"))
        ]
        lines.append(
            "Unedited held-out val exams (not used in the fit), percentiles 50 / 95 / 99: "
            f"{spread([h[2] for h in held])} / {spread([h[4] for h in held])} / "
            f"{spread([h[5] for h in held])}.\n"
        )
    keys: dict[tuple[str, str], None] = {}
    for e in reports[0]["exams"]:
        for group, members in e["ood"].items():
            for name in members:
                keys[(group, name)] = None
    rows = []
    for group, name in keys:
        medians, ratios, n = [], [], []
        for r in reports:
            pairs = [
                (e["ood"][group][name], e["ood"]["intact"]["intact"])
                for e in r["exams"]
                if name in e["ood"].get(group, {})
            ]
            if pairs:
                d = np.array(pairs)
                medians.append(float(np.median(d[:, 0])))
                ratios.append(float(np.median(d[:, 0] / d[:, 1])))
                n.append(len(d))
        rows.append([group, name, int(np.mean(n)), spread(medians), spread(ratios)])
    lines.append(
        "All CODE-Test exams on which the item exists. Distance: mean over the present leads of the "
        "Mahalanobis distance of the lead token from the val Gaussian of its lead (ridge 1e-3), "
        "median over exams; ratio: median over exams of the item's distance over the same exam's intact "
        "distance. "
        "Chord deletions and region deletions leave the visibility manifold; interpolated items, "
        "rate edits and segment edits are rebuilt from an edited signal.\n"
    )
    lines.append(table(["Group", "Item", "Exams", "Distance", "Ratio to intact"], rows))
    return "\n".join(lines)


def d4_section(reports: list[dict]) -> str:
    """Deleting a region's nodes against interpolating its samples and rebuilding."""
    classes = reports[0]["class_order"]
    lines = ["## D4: deleting a region's nodes against interpolating its samples and rebuilding\n"]
    rows = []
    for name in classes:
        c = classes.index(name)
        for region in ("pr", "qrs", "t"):
            gap, effect, rho = [], [], []
            for r in reports:
                lab = labels_of(r)[:, c] == 1
                dd, di = [], []
                for i, e in enumerate(r["exams"]):
                    states = e.get("regions", {}).get("beat_complete", {}).get("state_logits", {})
                    interp = e.get("region_controls", {}).get(f"interpolated:{region}")
                    if not lab[i] or region not in states or interp is None:
                        continue
                    base = e["intact_logits"][c]
                    dd.append(states[region][c] - base)
                    di.append(interp[c] - base)
                if len(dd) < 3:
                    continue
                dd_a, di_a = np.asarray(dd), np.asarray(di)
                gap.append(float(np.median(np.abs(dd_a - di_a))))
                effect.append(float(np.median(np.abs(dd_a))))
                rho.append(float(spearmanr(dd_a, di_a).statistic))
            if gap:
                rows.append([name, region.upper(), spread(effect), spread(gap), spread(rho)])
    lines.append(
        "Label-positive exams, beat-complete availability rule, the same node sets. 'Deletion effect' "
        "is the median absolute logit change of the deletion; 'gap' is the median absolute difference "
        "between the deletion's and the interpolation's logit changes; rho is their Spearman "
        "correlation over exams. The interpolation replaces the samples under the deleted nodes with "
        "the straight line between the surviving neighbours; the build then keeps only the gap-rule "
        "support nodes on that line and rebuilds the visibility graph.\n"
    )
    lines.append(
        table(["Class", "Region", "Deletion effect", "Gap, deletion vs interpolation", "rho"], rows)
    )
    return "\n".join(lines)


def boundary_cell(
    reports: list[dict], fn: Callable[[dict], np.ndarray]
) -> tuple[str, str, str, str]:
    """Median [IQR] over exams pooled over seeds, per-seed medians as mean (range), the
    share of the cohort that turns on, mean (range), and the cohort size per seed."""
    return _pooled_boundaries([fn(r) for r in reports])


def _pooled_boundaries(per: list[np.ndarray]) -> tuple[str, str, str, str]:
    n = ", ".join(str(v.size) for v in per)
    pooled = np.concatenate([v[np.isfinite(v)] for v in per])
    if pooled.size == 0:
        return "n/a", "n/a", spread([0.0] * len(per)), n
    q = np.percentile(pooled, [25, 50, 75])
    return (
        f"{q[1]:.0f} [{q[0]:.0f} to {q[2]:.0f}]",
        spread([median_or_nan(v) for v in per], 0),
        spread([float(np.isfinite(v).mean()) if v.size else np.nan for v in per]),
        n,
    )


def has_rate(r: dict) -> np.ndarray:
    return np.array([e["hr_bpm"] is not None for e in r["exams"]])


def ruler_cohort(r: dict, need_p: bool) -> np.ndarray:
    """Exams the ruler block edited whose ruler QRS (and for PR edits, PR and P wave) pass the
    ruler's quality rule."""
    key, quality = ("p_beats", "quality_pr") if need_p else ("aligned_beats", "quality_qrs")
    meta = [e.get("meta", {}).get("ruler", {}) for e in r["exams"]]
    return np.array([m.get(key, 0) > 0 and m.get(quality, False) for m in meta])


def ruler_logits(r: dict, key: str) -> np.ndarray:
    """Logits of a ruler item, NaN where more than 10% of the beats kept their shape."""
    return _feasible_logits(r, "ruler", key)


def _feasible_logits(r: dict, block: str, key: str) -> np.ndarray:
    out = block_logits(r, block, key)
    for i, e in enumerate(r["exams"]):
        frac = e.get("meta", {}).get(block, {}).get(key)
        if frac is not None and frac > 0.10:
            out[i] = np.nan
    return out


def sweep_boundary_feasible(
    r: dict, c: int, names: list[str], targets: list[float], cohort: np.ndarray
) -> np.ndarray:
    """:func:`sweep_boundary` over ruler items, from short to long, feasible targets only."""
    curves = np.stack([ruler_logits(r, n)[:, c] for n in names], axis=1)
    return _boundaries(curves, cohort, targets, logit_threshold(r, c), True)


def clinical_section(
    reports: list[dict], grafts: list[dict] | None, ruler: list[dict] | None
) -> str:
    """D1: the model's boundary for each class beside the criterion it is read against."""
    classes = reports[0]["class_order"]
    r0 = reports[0]
    lines = ["## D1: model boundaries by signal edit and rebuild, against the clinical criteria\n"]
    rows = []

    sb_st = (
        (
            "SB",
            False,
            "< 50 bpm (2018 ACC/AHA/HRS bradycardia guideline; SBC 2022); 60 bpm as a second line",
        ),
        ("ST", True, ">= 100 bpm"),
    )
    rate_edits = (
        ("interventions", "rate_targets_bpm", "gap_rule:", "uniform rate change, gap rule applied"),
        ("interventions", "rate_targets_bpm", "", "uniform rate change, no gap rule"),
        ("diastolic", "diastolic_targets_bpm", "", "interval-preserving rate change"),
        ("interventions", "rate_targets_bpm", "timing_only:", "control: beat timing inputs only"),
    )
    for name, rising, criterion in sb_st:
        c = classes.index(name)
        for block, key, prefix, label in rate_edits:
            if block not in r0["exams"][0]:
                continue
            rates = r0[key]
            names = [f"{prefix}rate_{t}" for t in rates]
            boundaries = [
                sweep_boundary(r, c, block, names, rates, rising, _negatives(r, c) & has_rate(r))
                for r in reports
            ]
            rows.append([name, criterion, f"{label} (bpm)", *_pooled_boundaries(boundaries)])
    if ruler is not None:
        r1 = ruler[0]
        for name, prefix, targets, criterion, label in (
            (
                "1dAVb",
                "pshift_ms_",
                r1["pr_targets_ms"],
                "PR > 200 ms (2018 ACC/AHA/HRS; SBC 2022); 220 ms (Minnesota 6-3, Glasgow definite)",
                "PR, P wave moved as a block (ruler ms)",
            ),
            ("1dAVb", "prwarp_ms_", r1["pr_targets_ms"], "as above", "PR, linear warp (ruler ms)"),
            ("RBBB", "qrs_ms_", r1["qrs_targets_ms"], "QRS >= 120 ms", "QRS duration (ruler ms)"),
            ("LBBB", "qrs_ms_", r1["qrs_targets_ms"], "QRS >= 120 ms", "QRS duration (ruler ms)"),
        ):
            c = classes.index(name)
            keys = [f"{prefix}{t}" for t in targets]
            need_p = name == "1dAVb"
            boundaries = [
                sweep_boundary_feasible(
                    r, c, keys, targets, _negatives(r, c) & ruler_cohort(r, need_p)
                )
                for r in ruler
            ]
            rows.append([name, criterion, label, *_pooled_boundaries(boundaries)])
    lines.append(
        "Exams negative for the class (label and intact call). The boundary is the edit value at which "
        "the call turns on (linear in the logit between targets), per exam; first column: median and "
        "interquartile range over the exams of all seeds that turn on; second: the per-seed medians, "
        "mean (range); third: the share of the cohort that turns on within the sweep. Rate rows use "
        "the exams with a measured heart rate. The uniform rate change scales every beat and gap (PR, "
        "QRS and QT with them); with the gap rule applied, slowed beats get the build's support nodes. "
        "The interval-preserving change scales only the time outside P onset to T offset; its targets "
        "above about 100 bpm are often infeasible. Duration rows set every aligned beat to the target "
        "on the landmarks of the external median-beat ruler, with the R-R kept and the visibility graph "
        "rebuilt. A beat is aligned when its R peak lies within 60 ms of a record R peak; about 10% of "
        "the beats, mostly the first and last of a lead, are not, and stay unedited. The rows use the "
        "exams whose ruler QRS (for PR, also the PR and P wave) passes the ruler's quality rule, and a "
        "target counts only where at most 10% of the aligned beats keep their shape.\n"
    )
    lines.append(
        table(
            [
                "Class",
                "Criterion",
                "Edit",
                "Boundary, exams",
                "Boundary, seeds",
                "Share that turns on",
                "n per seed",
            ],
            rows,
        )
    )
    af = classes.index("AF")

    def af_positives(r: dict) -> np.ndarray:
        return correct_calls(r, af)

    def kept(edit: str) -> str:
        key = variant_keys(r0, "", edit)[0]
        return per_seed(reports, lambda r: kept_share(r, af, block_logits(r, "interventions", key)))

    regular = kept("rr_regularized")
    ir = variant_keys(r0, "", "rr_irregularized")
    induced = per_seed(
        reports,
        lambda r: float(
            np.mean([induced_share(r, af, block_logits(r, "interventions", k)) for k in ir])
        ),
        3,
    )
    lines.append(
        "\nAF (criterion: irregular R-R together with absent P waves). R-R irregularity is neither "
        "needed nor enough for the AF call.\n"
    )
    lines.append(
        table(
            ["Edit", "Share", "n per seed"],
            [
                [
                    "AF-positive exams, R-R made regular (calls kept)",
                    regular,
                    n_per_seed(reports, af_positives),
                ],
                [
                    "AF-negative exams, AF R-R ratios imposed (calls induced)",
                    induced,
                    n_per_seed(reports, lambda r: _negatives(r, af)),
                ],
            ],
        )
    )
    rows = [
        ["one beat repeated, R-R kept", kept("template_rr")],
        ["one beat repeated, R-R regular", kept("template")],
    ]
    lines.append("\nSequence edits of the correctly called AF-positive exams (calls kept):\n")
    lines.append(table(["Edit", "AF calls kept"], rows))
    if grafts is not None and "AF:pr:normal:template" in grafts[0]["exams"][
        next(i for i, e in enumerate(grafts[0]["exams"]) if e["labels"][af])
    ].get("grafts", {}):
        rows = []
        n = n_per_seed(grafts, af_positives)
        for window, region in (("before the QRS (PR region)", "pr"), ("T region (control)", "t")):
            control = graft_control(grafts, af, region)
            for donor, source in (("normal", "normal"), ("af", "AF-positive")):
                for mode, label in (
                    ("template", "one template in every beat"),
                    ("beats", "a different donor beat in each beat"),
                ):
                    key = f"AF:{region}:{donor}:{mode}"
                    rows.append([window, source, label, _graft_kept(grafts, af, key), n, *control])
        rows.append(
            [
                "before the QRS, R-R made regular",
                "normal",
                "one template in every beat",
                _graft_kept(grafts, af, "AF:pr:normal:template+rr_regularized"),
                n,
                *graft_control(grafts, af, "pr"),
            ]
        )
        lines.append(
            "\nContent against beat-to-beat variation of the window before the QRS: correctly "
            "called AF-positive exams receive, in every beat of every lead with R-R kept, the "
            "region of a normal donor or of another AF-positive donor, either as one template "
            "beat in every beat or as the donor's own beats in turn. The T-region grafts are the "
            f"location control. Kept: share of the AF calls that stay. {CONTROL_TEXT}\n"
        )
        lines.append(
            table(
                [
                    "Window",
                    "Donor",
                    "Graft",
                    "AF calls kept",
                    "n per seed",
                    *CONTROL_COLUMNS,
                ],
                rows,
            )
        )
    return "\n".join(lines)


def ruler_section(reports: list[dict]) -> str:
    """Duration and amplitude edits on the ruler's landmarks, split into what compressing a
    wide QRS removes, what stretching a normal QRS induces, and what the amplitude edits do,
    and the QRS deletions that compare the ruler's QRS offset with the Prominence one."""
    classes = reports[0]["class_order"]
    lines = ["## Ruler edits: PR and QRS on the landmarks of an external median-beat ruler\n"]

    def n_and_share(c: int, key: str, *, induce: bool = False) -> tuple[str, str]:
        """Share of the cohort called after the edit, and the cohort size per seed, over the
        exams where the target is feasible."""

        sizes, shares = [], []
        for r in reports:
            logits = ruler_logits(r, key)
            cohort = _negatives(r, c) if induce else correct_calls(r, c)
            ok = cohort & ruler_cohort(r, classes[c] == "1dAVb") & np.isfinite(logits[:, c])
            sizes.append(str(int(ok.sum())))
            shares.append(_call_share(r, c, logits, ok))
        return ", ".join(sizes), spread(shares, 3 if induce else 2)

    rows = []
    for name in ("RBBB", "LBBB"):
        c = classes.index(name)
        for key, fact, label in (
            ("qrs_x0.5", "compress a wide QRS (calls kept)", "QRS x0.5"),
            ("qrs_x0.75", "compress a wide QRS (calls kept)", "QRS x0.75"),
            ("qrs_ms_90", "compress a wide QRS (calls kept)", "QRS set to 90 ms"),
            ("qrs_ms_110", "compress a wide QRS (calls kept)", "QRS set to 110 ms"),
            ("qrs_amp0.0", "amplitude (calls kept)", "QRS amplitude x0"),
            ("qrs_amp0.5", "amplitude (calls kept)", "QRS amplitude x0.5"),
            ("qrs_amp-1.0", "amplitude (calls kept)", "QRS inverted"),
        ):
            rows.append([name, fact, label, *n_and_share(c, key)])
        for ms in (120, 140, 160, 200):
            rows.append(
                [
                    name,
                    "stretch a normal QRS (negatives turned on)",
                    f"QRS set to {ms} ms",
                    *n_and_share(c, f"qrs_ms_{ms}", induce=True),
                ]
            )
    c = classes.index("1dAVb")
    for prefix, label in (("pshift_ms_", "P moved as a block"), ("prwarp_ms_", "linear warp")):
        for ms in (140, 160, 180, 200):
            edit = f"PR set to {ms} ms, {label}"
            rows.append(
                ["1dAVb", "shorten a long PR (calls kept)", edit, *n_and_share(c, f"{prefix}{ms}")]
            )
    aligned = [
        e["meta"]["ruler"]["aligned_beats"] / e["meta"]["ruler"]["beats"]
        for e in reports[0]["exams"]
        if e.get("meta", {}).get("ruler", {}).get("beats")
    ]
    lines.append(
        "Correctly called label-positive exams (calls kept) or label-negative exams called negative "
        "(negatives turned on), among the exams whose ruler measurement passes its quality rule; mean "
        "(range) over seeds, and n per seed. Every edit rebuilds the gap rule and the visibility "
        "graph. The ruler's landmarks are placed only on beats whose R peak lies within 60 ms of a "
        f"record R peak (median share of beats per exam {np.median(aligned):.2f}; the others, mostly "
        "the first and last beat of a lead, stay unedited). A target counts only for exams where at "
        "most 10% of the aligned beats keep their shape.\n"
    )
    lines.append(table(["Class", "Question", "Edit", "n per seed", "Share"], rows))

    rows = []
    for name in ("RBBB", "LBBB"):
        c = classes.index(name)

        def drops(r: dict, key: str, c=c) -> float:
            lg = block_logits(r, "ruler", key)[:, c]
            ok = correct_calls(r, c) & ruler_cohort(r, False) & np.isfinite(lg)
            return float(np.median(intact(r)[ok, c] - lg[ok])) if ok.any() else np.nan

        first = reports[0]
        cohort = correct_calls(first, c) & ruler_cohort(first, False)
        sel = [e["meta"]["ruler"] for e, ok in zip(first["exams"], cohort, strict=True) if ok]
        gaps = [m["qrs_offset_gap_ms"] for m in sel if m.get("qrs_offset_gap_ms") is not None]
        total = sum(m["terminal_nodes"] for m in sel)
        in_t = sum(m["terminal_in_t"] for m in sel) / total if total else np.nan
        rows.append(
            [
                name,
                f"{np.median(gaps) if gaps else np.nan:.0f}",
                f"{in_t:.2f}",
                *[
                    per_seed(reports, lambda r, k=k: drops(r, k))
                    for k in (
                        "delete:prominence_qrs",
                        "delete:ruler_qrs",
                        "delete:terminal",
                        "contiguous:terminal",
                    )
                ],
            ]
        )
    lines.append(
        "\nQRS offset check, correctly called positives. Offset gap: median over exams of the per-beat "
        "median of ruler QRS offset minus Prominence QRS offset (ms). Terminal nodes in T: share of the "
        "nodes between the two offsets that sit inside the Prominence T region. Drops: median of intact "
        "minus edited logit after deleting the nodes of the Prominence QRS, of the ruler QRS, of the "
        "terminal part between the two offsets, and of a same-size contiguous run outside the terminal "
        "part.\n"
    )
    lines.append(
        table(
            [
                "Class",
                "Offset gap (ms)",
                "Terminal nodes in T",
                "Drop, Prominence QRS",
                "Drop, ruler QRS",
                "Drop, terminal part",
                "Drop, contiguous control",
            ],
            rows,
        )
    )
    return "\n".join(lines)


def graft_ood(r: dict, key: str) -> float:
    """Median over exams of the graft's lead-token distance over the intact exam's."""
    return group_ood(r, "grafts", key, np.ones(len(r["exams"]), dtype=bool))


def _graft_kept(reports: list[dict], c: int, key: str) -> str:
    return per_seed(reports, lambda r: kept_share(r, c, block_logits(r, "grafts", key)))


def _graft_induced(r: dict, c: int, logits: np.ndarray) -> float:
    normal = ~labels_of(r).any(axis=1) & ~calls(r, intact(r))[:, c]
    return _call_share(r, c, logits, normal & np.isfinite(logits[:, c]))


def graft_control(reports: list[dict], c: int, region: str) -> list[str]:
    """The normal-into-normal graft of one region, for class ``c``: the share of exams it
    turns positive, the median logit shift, and the OOD ratio."""
    key = f"normal:{region}"
    induced, shifts = [], []
    for r in reports:
        logits = block_logits(r, "grafts", key)
        induced.append(_graft_induced(r, c, logits))
        ok = ~labels_of(r).any(axis=1) & np.isfinite(logits[:, c])
        if ok.any():
            shifts.append(float(np.median(logits[ok, c] - intact(r)[ok, c])))
    return [spread(induced), spread(shifts), per_seed(reports, lambda r: graft_ood(r, key))]


def n_per_seed(reports: list[dict], fn: Callable[[dict], np.ndarray]) -> str:
    return ", ".join(str(int(fn(r).sum())) for r in reports)


CONTROL_COLUMNS = ["Control: induced", "Control: logit shift", "Control: OOD ratio"]
CONTROL_TEXT = (
    "Control columns: the same region of a normal donor grafted into exams with no label "
    "(normal into normal), for the row's class: the share it turns positive, the median logit "
    "shift, and the OOD ratio. The splice itself moves the logit and the lead tokens, so graft "
    "effects are read only as call rates against this control."
)


def graft_section(reports: list[dict]) -> str:
    """Item 4 and D2: region grafts between exams, with the normal-donor control."""
    classes = reports[0]["class_order"]
    lines = ["## Grafts between exams (and D2 for the bundle branch blocks)\n"]
    incoming, outgoing = [], []
    for name, region in CONDUCTION.items():
        c = classes.index(name)
        n = n_per_seed(reports, lambda r, c=c: correct_calls(r, c))
        targets = (
            ["pr"]
            if region == "pr"
            else [f"qrs:{s}" for s in ("all", "v1v2", "lateral", "inferior")]
        )
        controls = {k: graft_control(reports, c, k) for k in (region, "t")}
        for target in (*targets, "t"):
            control = controls[target.partition(":")[0]]
            key = f"{name}:in:{target}"
            induced = spread(
                [_graft_induced(r, c, block_logits(r, "grafts", key)) for r in reports]
            )
            incoming.append(
                [name, key, induced, spread([graft_ood(r, key) for r in reports]), *control]
            )
            key = f"{name}:out:{target}"
            kept = _graft_kept(reports, c, key)
            outgoing.append(
                [name, key, n, kept, spread([graft_ood(r, key) for r in reports]), *control]
            )
    lines.append(
        "Positive into negative: exams with no label, called negative for the class intact, receive a "
        "region from a donor positive for the class (all leads, or only V1-V2, the lateral leads I, aVL, "
        "V5, V6, or the inferior leads II, III, aVF); 'in:t' grafts the same donor's T region (decoy); "
        "'normal:<region>' grafts a normal donor's region (the graft control: what the cut and the "
        "junction alone do). Induced: share that the graft turns positive. OOD: median ratio of the "
        f"lead-token distance to the intact exam's. {CONTROL_TEXT}\n"
    )
    lines.append(table(["Class", "Graft", "Induced", "OOD ratio", *CONTROL_COLUMNS], incoming))
    lines.append(
        "\nNegative into positive: correctly called positive exams receive a normal donor's region "
        "(same lead sets); 'out:t' grafts the donor's T region (decoy). Kept: share of the calls that "
        f"stay; n: correctly called positives per seed. {CONTROL_TEXT}\n"
    )
    lines.append(
        table(
            ["Class", "Graft", "n per seed", "Calls kept", "OOD ratio", *CONTROL_COLUMNS], outgoing
        )
    )
    c = classes.index("1dAVb")
    rows = []
    key = "1dAVb:in:pr"
    durations = []
    for r in reports:
        donors = [e.get("meta", {}).get("grafts", {}).get(key) for e in r["exams"]]
        durations.append([m["donor_ms"] if m else None for m in donors])
    for lo, hi in ((0, 200), (200, 240), (240, 280), (280, 1000)):
        cohorts = [np.array([d is not None and lo <= d < hi for d in seed]) for seed in durations]
        rates = [
            _call_share(r, c, block_logits(r, "grafts", key), cohort & ~calls(r, intact(r))[:, c])
            for r, cohort in zip(reports, cohorts, strict=True)
        ]
        label = f"{lo} to {hi}" if hi < 1000 else f">= {lo}"
        rows.append([label, int(cohorts[0].sum()), spread(rates)])
    lines.append(
        "\n1dAVb induction against the donor's PR (median over the donor's leads of its template "
        "beat's PR, Prominence delineation). Recipients: exams with no label. Control (normal PR "
        "into normal, 1dAVb): induced, logit shift, OOD ratio = "
        + " / ".join(graft_control(reports, c, "pr"))
        + ".\n"
    )
    lines.append(table(["Donor PR (ms)", "Recipients", "Induced"], rows))
    return "\n".join(lines)


def pwave_section(reports: list[dict]) -> str:
    """D5: the 1dAVb call when a long PR moves the P onset across the beat cut."""
    classes = reports[0]["class_order"]
    c = classes.index("1dAVb")
    targets = [
        int(k.split("_")[2].split(":")[0])
        for k in reports[0]["exams"][0]["pwave"]
        if k.endswith(":across")
    ]
    lines = ["## D5: where a long-PR P wave lands\n"]
    rows = []
    fractions = ("crossed_fraction", "across_unchanged_fraction", "within_unchanged_fraction")
    for group, lo, hi in (("< 70 bpm", 0, 70), ("70 to 90 bpm", 70, 90), (">= 90 bpm", 90, 1000)):
        cohorts = []
        for r in reports:
            hr = np.array([e["hr_bpm"] if e["hr_bpm"] is not None else np.nan for e in r["exams"]])
            cohorts.append((labels_of(r)[:, c] == 0) & (hr >= lo) & (hr < hi))
        for t in targets:
            key = f"pr_ms_{t}"
            row = [group, t]
            for version in ("across", "within"):
                shares = []
                for r, cohort in zip(reports, cohorts, strict=True):
                    lg = block_logits(r, "pwave", f"{key}:{version}")
                    ok = cohort & ~calls(r, intact(r))[:, c] & np.isfinite(lg[:, c])
                    shares.append(_call_share(r, c, lg, ok))
                row.append(spread(shares))
            meta = [
                e["meta"]["pwave"][key]
                for e, ok in zip(reports[0]["exams"], cohorts[0], strict=True)
                if ok
            ]
            row.extend(
                f"{np.mean([m[k] for m in meta]) if meta else np.nan:.2f}" for k in fractions
            )
            rows.append(row)
    lines.append(
        "1dAVb-negative exams (label and intact call) by their heart rate. 'Across': the P wave and the "
        "diastole before it move earlier with the beat cuts kept, so a P onset before the cut lands in "
        "the previous beat graph. 'Within': the same PR inside each beat (beats without room keep their "
        "shape). Called: share called 1dAVb. Crossed: share of the edited beats whose P onset passes the "
        "cut. Unchanged: share of beats that keep their PR (no room after the previous T offset, or "
        "inside the beat). PR is in the units of the Prominence delineation and is not read against the "
        "clinical criterion.\n"
    )
    lines.append(
        table(
            [
                "Heart rate",
                "PR (ms)",
                "Called, across",
                "Called, within",
                "Crossed",
                "Unchanged, across",
                "Unchanged, within",
            ],
            rows,
        )
    )
    return "\n".join(lines)


def group_ood(r: dict, group: str, key: str, cohort: np.ndarray) -> float:
    """Median over the cohort exams of the item's lead-token distance over the intact exam's."""
    d = [
        e["ood"][group][key] / e["ood"]["intact"]["intact"]
        for e, ok in zip(r["exams"], cohort, strict=True)
        if ok and key in e.get("ood", {}).get(group, {})
    ]
    return float(np.median(d)) if d else np.nan


def interaction_array(r: dict, key: str) -> np.ndarray:
    """``[E, P, P, C]`` interactions of one kind (``pairs_logit``, ``territories_prob``, ...)."""
    return np.array([e["interactions"][key] for e in r["exams"]], dtype=float)


def size_term(by_size: np.ndarray, lo: int, hi: int) -> np.ndarray:
    """Mean pair term over all subsets ``S`` with ``lo <= |S| <= hi`` from the per-size
    means ``by_size`` ``[n - 1, ...]`` (row ``s`` is the mean over the ``C(n-2, s)``
    subsets of size ``s``); a negative bound counts from the end, so ``-1`` is the
    pair against all other players. NaN when the range is empty."""
    sizes = np.arange(by_size.shape[0])
    lo, hi = (k + sizes.size if k < 0 else k for k in (lo, hi))
    weight = np.array([math.comb(int(sizes[-1]), int(k)) for k in sizes], dtype=float)
    weight *= (sizes >= lo) & (sizes <= hi)
    if weight.sum() == 0:
        return np.full(by_size.shape[1:], np.nan)
    return np.tensordot(weight / weight.sum(), by_size, axes=1)


SIZE_RANGES = {
    "|S| = 0 (pair alone)": (0, 0),
    "|S| = 1": (1, 1),
    "|S| = 2 to n-3": (2, -2),
    "All other leads present (|S| = n-2)": (-1, -1),
}
TERRITORY_SIZE_RANGES = {
    "No other territory": (0, 0),
    "One other": (1, 1),
    "All other territories present": (-1, -1),
}


INTERACTION_PAIRS = {
    "RBBB": (("V1", "I"), ("V1", "V6"), ("V2", "I"), ("V2", "V6"), ("V1", "V2")),
    "LBBB": (("V6", "V1"), ("I", "V1"), ("V5", "V2"), ("V6", "V3"), ("I", "V6")),
    "1dAVb": (("II", "V1"), ("I", "II"), ("II", "aVF")),
}


def interaction_section(reports: list[dict], random: list[dict]) -> str:
    classes = reports[0]["class_order"]
    names = list(reports[0]["territories"])
    rand = list({r["seed"]: r for r in random}.values())
    lines = [
        "## Round 3, analysis 1: pairwise interaction in the lead game\n",
        "Shapley interaction index (Grabisch and Roubens) from the 4,096 exact lead subsets of "
        "each exam, on correct calls of the class. Positive: the pair gives more together than "
        "the sum of its parts (the leads complement each other); negative: one of the two gives "
        "most of what both give (substitutes, or a saturated logit). Territories are merged "
        "players: septal V1-V2, lateral I, aVL, V5, V6, inferior II, III, aVF, rest aVR, V3, V4. "
        "Each cell: mean over the cohort per seed, then mean (range) over seeds. The random "
        "column is the random-weight copy of each seed on the same exams.\n",
    ]

    def cell(key: str, c: int, i: int, j: int, *, by_trained: bool = False) -> str:
        vals = []
        for r in rand if by_trained else reports:
            base = next(t for t in reports if t["seed"] == r["seed"]) if by_trained else r
            ok = correct_calls(base, c)
            if not ok.any():
                continue
            vals.append(float(np.nanmean(interaction_array(r, key)[ok, i, j, c])))
        return spread(vals)

    def size_cell(key: str, c: int, i: int, j: int, lo: int, hi: int) -> str:
        vals = []
        for r in reports:
            v = [
                size_term(np.array(e["interactions"][key], dtype=float)[:, i, j, c], lo, hi)
                for e, ok in zip(r["exams"], correct_calls(r, c), strict=True)
                if ok
            ]
            if v:
                vals.append(float(np.nanmean(v)))
        return spread(vals)

    def pair_table(
        title: str,
        prefix: str,
        players: Sequence[str],
        pairs: dict[str, tuple[tuple[str, str], ...]],
        ranges: dict[str, tuple[int, int]],
    ) -> str:
        rows = []
        for name, selected in pairs.items():
            c = classes.index(name)
            n = n_per_seed(reports, lambda r, c=c: correct_calls(r, c))
            for a, b in selected:
                i, j = players.index(a), players.index(b)
                terms = [
                    size_cell(f"{prefix}_logit_by_size", c, i, j, lo, hi)
                    for lo, hi in ranges.values()
                ]
                rows.append(
                    [
                        name,
                        f"{a} x {b}",
                        cell(f"{prefix}_logit", c, i, j),
                        *terms,
                        cell(f"{prefix}_prob", c, i, j),
                        cell(f"{prefix}_logit", c, i, j, by_trained=True),
                        n,
                    ]
                )
        return table(
            [
                "Class",
                title,
                "Logit index",
                *[f"Logit, {k}" for k in ranges],
                "Probability index",
                "Random weights, logit",
                "n per seed",
            ],
            rows,
        )

    territories = tuple(combinations(names, 2))
    selected = {name: territories for name in ("RBBB", "LBBB", "1dAVb", "SB", "ST", "AF")}
    ranges = {k.lower(): v for k, v in TERRITORY_SIZE_RANGES.items()}
    lines.append(
        "\nThe index weights every size of the subset S that the pair joins equally. The size "
        "columns split the logit index: the mean of v(S+ij) - v(S+i) - v(S+j) + v(S) over the "
        "subsets of that size. Small subsets sit far from the validation exams (last table), so "
        "read a sign as conjunction or redundancy only where it holds with the other leads "
        "present.\n"
    )
    lines.append(pair_table("Territory pair", "territories", names, selected, ranges))
    lines.append("\nLead pairs named by the criteria; n is the number of present leads.\n")
    lines.append(pair_table("Lead pair", "pairs", LEADS, INTERACTION_PAIRS, SIZE_RANGES))
    iu = np.triu_indices(len(LEADS), 1)
    rows = []
    for name in classes:
        c = classes.index(name)
        out = []
        for key in ("pairs_logit", "pairs_prob"):
            means, negs = [], []
            for r in reports:
                ok = correct_calls(r, c)
                if not ok.any():
                    continue
                v = interaction_array(r, key)[ok][:, iu[0], iu[1], c]
                means.append(float(np.nanmean(v)))
                negs.append(float(np.nanmean(v < 0)))
            out += [spread(means, 3), spread(negs)]
        for lo, hi, what in ((0, 1, "share"), (5, -1, "share"), (5, -1, "mean"), (-1, -1, "share")):
            vals = []
            for r in reports:
                ok = correct_calls(r, c)
                if not ok.any():
                    continue
                v = np.concatenate(
                    [
                        size_term(
                            np.array(e["interactions"]["pairs_logit_by_size"], dtype=float),
                            lo,
                            hi,
                        )[iu[0], iu[1], c]
                        for e, keep in zip(r["exams"], ok, strict=True)
                        if keep
                    ]
                )
                v = v[np.isfinite(v)]
                vals.append(float(np.mean(v < 0) if what == "share" else np.mean(v)))
            out.append(spread(vals, 2 if what == "share" else 3))
        rows.append([name, *out, n_per_seed(reports, lambda r, c=c: correct_calls(r, c))])
    lines.append(
        "\nAll 66 lead pairs, correct calls. The last four columns split the logit terms by "
        "the size of the subset the pair joins (mean over all subsets in the range).\n"
    )
    lines.append(
        table(
            [
                "Class",
                "Mean, logit",
                "Share < 0, logit",
                "Mean, probability",
                "Share < 0, probability",
                "Share < 0, |S| <= 1",
                "Share < 0, |S| >= 5",
                "Mean, |S| >= 5",
                "Share < 0, all other leads present",
                "n per seed",
            ],
            rows,
        )
    )
    if "state_distance_by_size" in reports[0]["exams"][0]["interactions"]:
        sizes = len(reports[0]["exams"][0]["interactions"]["state_distance_by_size"])

        def distance(r: dict, k: int) -> float:
            values = (e["interactions"]["state_distance_by_size"] for e in r["exams"])
            return float(np.mean([v[k] for v in values if len(v) == sizes]))

        rows = []
        for k in range(sizes):
            rows.append([k + 1, spread([distance(r, k) for r in reports])])
        lines.append(
            "\nOut-of-distribution distance of the lead states after the lead layers, by subset "
            "size: mean over subsets of that size and over all exams of the distance from the "
            "validation exams (fitted on full exams) over that of the full exam.\n"
        )
        lines.append(table(["Leads in the subset", "Distance / full exam"], rows))
    return "\n".join(lines)


def item_cohort(r: dict, group: str, key: str, base: np.ndarray) -> np.ndarray:
    return base & np.isfinite(block_logits(r, group, key)[:, 0])


def kept_and_drop(r: dict, c: int, group: str, key: str, base: np.ndarray) -> tuple[float, float]:
    lg = block_logits(r, group, key)
    ok = base & np.isfinite(lg[:, c])
    if not ok.any():
        return np.nan, np.nan
    return float(calls(r, lg)[ok, c].mean()), float(np.mean(intact(r)[ok, c] - lg[ok, c]))


def random_drop(
    random: list[dict], reports: list[dict], c: int, group: str, key: str, cohort
) -> str:
    vals = []
    for rr in random:
        r = next(t for t in reports if t["seed"] == rr["seed"])
        lg = block_logits(rr, group, key)
        ok = cohort(r) & np.isfinite(lg[:, c])
        if ok.any():
            vals.append(float(np.mean(intact(rr)[ok, c] - lg[ok, c])))
    return spread(vals)


def quality(r: dict, block: str, flag: str) -> np.ndarray:
    return np.array([bool(e.get("meta", {}).get(block, {}).get(flag, False)) for e in r["exams"]])


def _edit_cells(
    reports: list[dict],
    random: list[dict],
    c: int,
    group: str,
    key: str,
    cohort: Callable[[dict], np.ndarray],
) -> list[str]:
    kept, drops, ood = [], [], []
    for r in reports:
        ok = cohort(r)
        share, drop = kept_and_drop(r, c, group, key, ok)
        kept.append(share)
        drops.append(drop)
        ood.append(group_ood(r, group, key, ok))
    return [
        spread(kept),
        spread(drops),
        spread(ood),
        random_drop(random, reports, c, group, key, cohort),
    ]


def morphology_section(reports: list[dict], random: list[dict]) -> str:
    classes = reports[0]["class_order"]
    lines = [
        "## Round 3, analysis 2: morphology at constant QRS duration\n",
        "Correct calls whose ruler QRS passes the ruler's quality rule. Inside the ruler QRS of "
        "the class's leads (RBBB: V1-V2; LBBB: I, aVL, V5, V6), a persistence simplification "
        "removes pairs of consecutive extrema (peak and valley) whose amplitude difference is "
        "below tau times the window's peak-to-peak amplitude, never the main peak, and the "
        "line between the neighbours replaces them (gap rule and visibility graph rebuilt). The "
        "QRS onset, offset and main peak stay. Controls: as many other QRS nodes of the same "
        "beats removed the same way (matched), the same simplification in II, III, aVF (wrong "
        "leads), and in the Prominence T window of the class's leads. Kept: share of the "
        "correct calls still called; drop: mean logit drop; OOD: median lead-token distance "
        "over the intact exam's; random: mean logit drop of the random-weight copy; nodes: "
        "median removed per exam; short: share of the notch nodes the matched control could "
        "not match (too few other QRS nodes).\n",
    ]
    rows = []
    for name in ("RBBB", "LBBB"):
        c = classes.index(name)
        for tau in reports[0]["morphology_taus"]:
            for edit in ("notch", "matched", "wrong_leads", "t_window"):
                key = f"{name}:{edit}:{tau}"

                def cohort(r: dict, key=key, c=c) -> np.ndarray:
                    base = correct_calls(r, c) & quality(r, "morphology", "quality_qrs")
                    return item_cohort(r, "morphology", key, base)

                effects = _edit_cells(reports, random, c, "morphology", key, cohort)
                nodes, short = [], []
                for r in reports:
                    meta = [
                        e["meta"]["morphology"]
                        for e, ok in zip(r["exams"], cohort(r), strict=True)
                        if ok
                    ]
                    if meta:
                        nodes.append(float(np.median([m[f"{key}:nodes"] for m in meta])))
                    if edit == "matched":
                        want = sum(m[f"{name}:notch:{tau}:nodes"] for m in meta)
                        if want:
                            short.append(sum(m[f"{key}:short"] for m in meta) / want)
                missing = spread(short) if edit == "matched" else ""
                rows.append(
                    [
                        name,
                        tau,
                        edit,
                        *effects,
                        spread(nodes, 0),
                        missing,
                        n_per_seed(reports, cohort),
                    ]
                )
    lines.append(
        table(
            [
                "Class",
                "tau",
                "Edit",
                "Kept",
                "Logit drop",
                "OOD",
                "Random: drop",
                "Nodes",
                "Short",
                "n per seed",
            ],
            rows,
        )
    )

    def strength(r: dict, name: str, tau: float, when: str) -> float:
        c = classes.index(name)
        base = correct_calls(r, c) & quality(r, "morphology", "quality_qrs")
        m = [
            e["meta"]["morphology"]
            for e, ok in zip(r["exams"], base, strict=True)
            if ok and f"{name}:notch:{tau}:beats" in e["meta"].get("morphology", {})
        ]
        beats = sum(x[f"{name}:notch:{tau}:beats"] for x in m)
        return (
            sum(x[f"{name}:notch:{tau}:two_maxima_{when}"] for x in m) / beats if beats else np.nan
        )

    rows = [
        [
            name,
            tau,
            per_seed(reports, lambda r, n=name, t=tau: strength(r, n, t, "before")),
            per_seed(reports, lambda r, n=name, t=tau: strength(r, n, t, "after")),
        ]
        for name in ("RBBB", "LBBB")
        for tau in reports[0]["morphology_taus"]
    ]
    lines.append(
        "\nEdit strength: share of the beats of the edited leads (same exams) with at least "
        "two local maxima inside the ruler QRS, before and after the notch edit.\n"
    )
    lines.append(table(["Class", "tau", "Two maxima, before", "Two maxima, after"], rows))
    return "\n".join(lines)


def prrate_section(reports: list[dict]) -> str:
    classes = reports[0]["class_order"]
    c = classes.index("1dAVb")
    targets = reports[0]["pr_targets_ms"]
    lines = [
        "## Round 3, analysis 3: the 1dAVb P-shift boundary against heart rate and lead set\n",
        "Exams negative for 1dAVb (label and intact call) whose ruler PR passes the ruler's "
        "quality rule. The ruler PR is set by moving the P wave as a block (gap rule and "
        "visibility graph rebuilt): at the stored rate in all leads, in the limb leads only "
        "(I, II, III, aVR, aVL, aVF), and after the interval-preserving rate change to 60, 80 "
        "and 100 bpm (P onset to T offset kept, so the PR stays as set). The decoy moves the "
        "Prominence T wave by the same displacement as the P wave (earlier when the PR grows). "
        "A target counts only where at most 10% of the asked beats kept their shape; an exam "
        "enters a rate row only when the rate change itself was feasible. Columns as in D1; "
        "'on at start' is the share already called at the shortest feasible target.\n",
    ]

    cohorts = [
        _negatives(r, c)
        & quality(r, "prrate", "quality_pr")
        & np.array([e.get("meta", {}).get("prrate", {}).get("p_beats", 0) > 0 for e in r["exams"]])
        for r in reports
    ]
    coverage = {
        "native:pshift": "P shift, stored rate, all leads",
        "decoy:tshift": "decoy: T wave moved",
    }
    shown = [i for i, t in enumerate(targets) if 200 <= t <= 280]
    rows, coverage_rows = [], []
    for prefix, label in (
        ("native:pshift", "stored rate, all leads"),
        ("limb:pshift", "stored rate, limb leads only"),
        *[
            (f"rate_{b}:pshift", f"{b} bpm (interval-preserving), all leads")
            for b in reports[0]["pr_rate_bpm"]
        ],
        ("decoy:tshift", "decoy: T wave moved by the same displacement"),
    ):
        boundaries, starts = [], []
        covered: list[list[float]] = [[] for _ in shown]
        for r, cohort in zip(reports, cohorts, strict=True):
            curves = np.stack(
                [_feasible_logits(r, "prrate", f"{prefix}_ms_{t}")[:, c] for t in targets], axis=1
            )
            thr = logit_threshold(r, c)
            boundaries.append(_boundaries(curves, cohort, targets, thr, True))
            feasible = np.isfinite(curves)
            exams = np.flatnonzero(cohort & feasible.any(axis=1))
            first = curves[exams, feasible[exams].argmax(axis=1)]
            starts.append(float(np.mean(first >= thr)) if first.size else np.nan)
            if prefix in coverage:
                for column, i in zip(covered, shown, strict=True):
                    column.append(float(feasible[cohort, i].mean()))
        rows.append([label, *_pooled_boundaries(boundaries), spread(starts)])
        if prefix in coverage:
            coverage_rows.append([coverage[prefix], *map(spread, covered)])
    lines.append(
        table(
            [
                "Edit",
                "Turns on at (ruler PR, ms)",
                "Per-seed medians",
                "Share turning on",
                "n per seed",
                "On at start",
            ],
            rows,
        )
    )
    lines.append(
        "\nCoverage near the boundary: share of the cohort (all of the exams above, before the "
        "rate change) in which the target counts. The decoy moves the T wave into an ST "
        "segment that ends at the Prominence QRS offset, so long targets often cannot be "
        "placed.\n"
    )
    lines.append(table(["Edit", *[f"{targets[i]} ms" for i in shown]], coverage_rows))
    return "\n".join(lines)


def sinus_section(reports: list[dict], random: list[dict]) -> str:
    classes = reports[0]["class_order"]
    rates = reports[0]["sinus_rate_bpm"]
    lines = [
        "## Round 3, analysis 4: the sinus criterion of SB and ST\n",
        "The nodes inside the ruler P window (P onset to P offset, placed on each beat from "
        "the nearest record R peak) replaced by the straight line between its ends, with the "
        "gap rule and the visibility graph rebuilt; control: the same in the Prominence T "
        "window. Cohorts pass the ruler's PR quality rule. Correct calls: label-positive "
        "exams called intact. Turned on by the rate edit: label-negative exams not called "
        "intact that the uniform rate change (gap rule) to the row's rate turns on; their "
        "P and T removals act on the rate-edited exam. Kept: share still called; drop: mean "
        "logit drop from the exam before the removal; OOD and random as in analysis 2.\n",
    ]
    rows = []
    for name in ("SB", "ST"):
        c = classes.index(name)
        bpm = rates[name]
        for edit in ("p_removed", "t_removed"):

            def pos(r: dict, edit=edit, c=c) -> np.ndarray:
                base = correct_calls(r, c) & quality(r, "sinus", "quality_pr")
                return item_cohort(r, "sinus", edit, base)

            effects = _edit_cells(reports, random, c, "sinus", edit, pos)
            rows.append([name, "correct calls", edit, *effects, n_per_seed(reports, pos)])

            key = f"{name}:rate+{edit}"
            kept, drops, ood, sizes = [], [], [], []
            for r in reports:
                rate = block_logits(r, "sinus", f"{name}:rate")
                base = (
                    _negatives(r, c) & quality(r, "sinus", "quality_pr") & np.isfinite(rate[:, c])
                )
                base[base] = calls(r, rate[base])[:, c]
                ok = item_cohort(r, "sinus", key, base)
                sizes.append(str(int(ok.sum())))
                if ok.any():
                    logits = block_logits(r, "sinus", key)
                    kept.append(_call_share(r, c, logits, ok))
                    drops.append(float(np.mean(rate[ok, c] - logits[ok, c])))
                    ood.append(group_ood(r, "sinus", key, ok))
            rows.append(
                [
                    name,
                    f"turned on at {bpm} bpm",
                    edit,
                    spread(kept),
                    spread(drops),
                    spread(ood),
                    "",
                    ", ".join(sizes),
                ]
            )
    lines.append(
        table(
            ["Class", "Cohort", "Edit", "Kept", "Logit drop", "OOD", "Random: drop", "n per seed"],
            rows,
        )
    )
    return "\n".join(lines)


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--audit-dirs", nargs="+", type=Path, required=True)
    p.add_argument("--ig-dir", type=Path, default=None)
    p.add_argument(
        "--ood-audit-dir",
        type=Path,
        default=None,
        help="explain_audit.py reports written with --ood-dir; adds the OOD section",
    )
    p.add_argument("--ood-reference-dir", type=Path, default=None)
    p.add_argument(
        "--phase2-dirs",
        nargs="+",
        type=Path,
        default=None,
        help="explain_audit.py reports with the grafts and pwave blocks; adds the D1, graft and D5 sections",
    )
    p.add_argument(
        "--round3-dirs",
        nargs="+",
        type=Path,
        default=None,
        help="explain_audit.py reports (trained and random-weight) with the interactions, "
        "morphology, prrate and sinus blocks; adds the round-3 sections",
    )
    p.add_argument("--output", type=Path, required=True)
    return p


def main() -> None:
    args = _parser().parse_args()
    reports = load(args.audit_dirs, "seed")
    random = load(args.audit_dirs, "random_seed")
    rng = np.random.default_rng(0)
    first = reports[0]["exams"][0]
    sections = [
        f"# LYNX explanation audit\n\nSeeds: {[r['seed'] for r in reports]}; random-weight copies: {[r['seed'] for r in random]}; exams: {len(reports[0]['exams'])}.\n"
    ]
    if args.ig_dir is not None:
        sections.append(ig_section(args.ig_dir))
    if "regions" in first:
        sections.append(region_section(reports, random))
    if "interventions" in first:
        sections.append(dissociation_section(reports))
    if "interventions" in first or "diastolic" in first:
        sections.append(rate_section(reports))
    if "leads" in first:
        sections.append(lead_section(reports, random, rng))
    if "chords" in first:
        sections.append(chord_section(reports, random))
    if "segments" in first:
        sections.append(segment_section(reports, random))
    if "units" in first:
        sections.append(unit_section(reports, random, rng))
    if "region_controls" in first:
        sections.append(d4_section(reports))
    if args.ood_audit_dir is not None:
        sections.append(ood_section(load([args.ood_audit_dir], "seed"), args.ood_reference_dir))
    if args.phase2_dirs is not None:
        phase2 = load(args.phase2_dirs, "seed")
        has = phase2[0]["exams"][0]
        sections.append("# Phase 2")
        sections.append(
            clinical_section(
                reports, phase2 if "grafts" in has else None, phase2 if "ruler" in has else None
            )
        )
        if "ruler" in has:
            sections.append(ruler_section(phase2))
        if "grafts" in has:
            sections.append(graft_section(phase2))
            sections.append(ood_section(phase2, args.ood_reference_dir))
        if "pwave" in has:
            sections.append(pwave_section(phase2))
    if args.round3_dirs is not None:
        round3 = load(args.round3_dirs, "seed")
        round3_random = load(args.round3_dirs, "random_seed")
        has = round3[0]["exams"][0]
        sections.append("# Round 3")
        if "interactions" in has:
            sections.append(interaction_section(round3, round3_random))
        sections.append(morphology_section(round3, round3_random))
        sections.append(prrate_section(round3))
        sections.append(sinus_section(round3, round3_random))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n\n".join(sections) + "\n")


if __name__ == "__main__":
    main()
