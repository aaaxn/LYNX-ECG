"""Observational agreement of the CODE-Test calls with the readers and with the ruler.

Two analyses on the 827 CODE-Test exams, six classes and one saved evaluation per seed
(``codetest.npz`` from ``evaluate``: ids, labels, logits, thresholds, class_names).

``readers``: the agreement of each reader group and of the model with the gold standard,
and whether the model's errors and low-margin calls fall on the exams where the readers
disagree. The control is a permutation of the disagreement flag among exams with the same
gold label. Model-minus-reader intervals cover the trainee groups and dnn only: the gold
standard is the two cardiologists' common call wherever they agree (except where a third
cardiologist overruled both), so their F1 against it is not a reader comparison.

``ruler``: the share of exams the model calls against a ruler measurement, beside the same
curve for the gold label, a logistic boundary of both, and the place of every false
positive and false negative on the measurement axis relative to the clinical reference
lines. The ruler CSV comes from ``scripts/explain/ruler_landmarks.py``.

The decision rule is ``training.metrics.positive_calls`` with the thresholds stored in each
checkpoint (tuned on val). No threshold, band or cut is fitted on CODE-Test: the bin edges
and bands come from the clinical reference lines in ``CRITERIA`` and from the ruler error
on the held-out (even) LUDB records, fixed before the curves were read.

The reader CSVs of the CODE-Test release have no exam id: row i is tracing i (release
README). The npz ids are the row indices (``pack_codetest.py`` writes ``exam_id =
arange``). Both subcommands check that the npz labels equal ``gold_standard.csv`` row by
row; ``ruler`` also reports the agreement of the graph dataset's R-peak heart rate with the
ruler's heart rate of the raw row, beside the same figure for a shuffled row order.
"""

from __future__ import annotations

import argparse
import itertools
import json
from dataclasses import dataclass, replace
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logit
from scipy.stats import beta

from training.checkpoint import load_checkpoint, require_checkpoint_thresholds
from training.metrics import compute_metrics, positive_calls

CLASSES = ("1dAVb", "RBBB", "LBBB", "SB", "AF", "ST")
CARDIOLOGISTS = ("cardiologist1", "cardiologist2")
TRAINEES = ("cardiology_residents", "emergency_residents", "medical_students")
READERS = (*CARDIOLOGISTS, *TRAINEES, "dnn")
N_PERM = 200_000
PERM_CHUNK = 10_000
N_BOOT = 2_000
N_BOOT_FIT = 1_000
HR_SPREAD_MAX = 5.0
BUCKETS = (
    "at the lines",
    "near",
    "far, measurement agrees with gold",
    "far, measurement agrees with call",
    "unmeasured",
)


@dataclass(frozen=True)
class Criterion:
    """A class's clinical reference lines on one ruler measurement.

    ``positive_below``: the criterion holds below the main line (SB), else above it.
    ``tol``: the ruler's 90th-percentile absolute error on the held-out (even) LUDB records.
    ``gross``: the gross-error limit of that LUDB check (40 ms for intervals, 5 bpm for heart rate).
    ``step``, ``lo``, ``hi``: the fixed grid of the curve bins; the lines are added as edges.
    The boundary fit uses the exams within ``3 * gross`` of the main line.
    """

    measure: str
    unit: str
    quality: str | None
    lines: tuple[tuple[float, str], ...]
    main: float
    positive_below: bool
    tol: float
    gross: float
    step: float
    lo: float
    hi: float


PR_TOL, QRS_TOL, HR_TOL = 14.2, 16.2, 0.9


def _qrs_criterion(incomplete: str, complete: str) -> Criterion:
    return Criterion(
        "qrs",
        "ms",
        "quality_qrs",
        (
            (110.0, incomplete),
            (115.0, "CODE-2020 Methods: label rejected below 115 ms"),
            (120.0, complete),
        ),
        120.0,
        False,
        QRS_TOL,
        40.0,
        10.0,
        70.0,
        200.0,
    )


CRITERIA = {
    "1dAVb": Criterion(
        "pr",
        "ms",
        "quality_pr",
        (
            (190.0, "CODE-2020 Methods: label rejected below 190 ms"),
            (200.0, "BRADY-2018 Table 3; SBC-2022 4.1.1.1; Glasgow borderline"),
            (220.0, "Minnesota 6-3; Glasgow definite"),
        ),
        200.0,
        False,
        PR_TOL,
        40.0,
        20.0,
        100.0,
        320.0,
    ),
    "RBBB": _qrs_criterion(
        "AHA-III incomplete RBBB 110-120 ms; Glasgow 2.6",
        "AHA-III p. e236; SBC-2022 7.1.2; Minnesota 7-2-1",
    ),
    "LBBB": _qrs_criterion(
        "AHA-III incomplete LBBB 110-119 ms; Minnesota 7-6",
        "AHA-III p. e237; SBC-2022 7.1.1; Minnesota 7-1-1",
    ),
    "SB": Criterion(
        "hr",
        "bpm",
        None,
        (
            (50.0, "BRADY-2018 Table 3; SBC-2022 3.2.3.2; Minnesota 8-8; Glasgow; CODE-2020"),
            (60.0, "NIH definition, cited and set aside by BRADY-2018 2.2"),
        ),
        50.0,
        True,
        HR_TOL,
        5.0,
        5.0,
        35.0,
        100.0,
    ),
    "ST": Criterion(
        "hr",
        "bpm",
        None,
        ((100.0, "SVT-2015 Table 3; SBC-2022 3.2.3.5; Minnesota 8-7; Glasgow; CODE-2020"),),
        100.0,
        False,
        HR_TOL,
        5.0,
        5.0,
        60.0,
        130.0,
    ),
}
AF_RR_EDGES = (0.0, 0.02, 0.04, 0.07, 0.1, 0.2, 0.4, np.inf)
AF_P_AMP = 0.05


@dataclass(frozen=True)
class Seeds:
    """Model outputs aligned to the rows of the CODE-Test release, classes in ``CLASSES``."""

    names: tuple[str, ...]
    gold: np.ndarray
    calls: np.ndarray
    margins: np.ndarray
    macro_f1: tuple[float, ...]

    @property
    def majority(self) -> np.ndarray:
        """[N, C] bool, called by more than half of the seeds."""
        return self.calls.sum(axis=0) * 2 > self.calls.shape[0]

    @property
    def errors(self) -> np.ndarray:
        """[S, N, C] bool, call differs from gold."""
        return self.calls != self.gold[None].astype(bool)


def read_annotations(directory: Path) -> dict[str, pd.DataFrame]:
    out = {}
    for name in ("gold_standard", *READERS):
        frame = pd.read_csv(directory / f"{name}.csv")
        frame = frame.drop(columns=[c for c in frame.columns if c.startswith("Unnamed")])
        if list(frame.columns) != list(CLASSES):
            raise ValueError(f"{name}.csv columns {list(frame.columns)} != {list(CLASSES)}")
        out[name] = frame
    return out


def load_seeds(pairs: list[tuple[Path, Path]], gold: pd.DataFrame) -> Seeds:
    """Read one (codetest.npz, checkpoint) pair per seed and check each against its sources.

    Checks: ids are the row indices 0..N-1; labels equal gold_standard.csv for every exam
    and class, matched by class name; the npz thresholds equal the checkpoint's; macro F1
    recomputed from the npz equals the stored ``codetest.json`` beside it.
    """
    calls, margins, f1s, names = [], [], [], []
    for npz_path, ckpt_path in pairs:
        z = np.load(npz_path)
        ids = z["ids"].astype(np.int64)
        if not np.array_equal(ids, np.arange(len(gold))):
            raise ValueError(f"{npz_path}: ids are not the rows 0..{len(gold) - 1}")
        class_names = [str(c) for c in z["class_names"]]
        order = [class_names.index(c) for c in CLASSES]
        labels = z["labels"][:, order]
        if not np.array_equal(labels, gold.to_numpy()):
            bad = np.argwhere(labels != gold.to_numpy())
            raise ValueError(f"{npz_path}: labels differ from gold_standard.csv at {bad[:5]}")
        thresholds = np.asarray(z["thresholds"], dtype=np.float64)
        stored = require_checkpoint_thresholds(
            load_checkpoint(ckpt_path), num_classes=len(class_names)
        )
        if not np.array_equal(thresholds, stored):
            raise ValueError(f"{npz_path}: thresholds {thresholds} != checkpoint {stored}")
        logits = z["logits"].astype(np.float64)
        f1 = compute_metrics(z["labels"], logits, class_names=class_names, threshold=thresholds)
        reported = json.loads(npz_path.with_suffix(".json").read_text())["metrics"]["f1/macro"]
        if abs(f1["f1/macro"] - reported) > 1e-12:
            raise ValueError(f"{npz_path}: macro F1 {f1['f1/macro']} != stored {reported}")
        calls.append(positive_calls(logits, thresholds)[:, order])
        margins.append((logits - logit(thresholds))[:, order])
        f1s.append(f1["f1/macro"])
        names.append(npz_path.parent.name)
    return Seeds(tuple(names), gold.to_numpy(), np.stack(calls), np.stack(margins), tuple(f1s))


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    if n == 0:
        return (np.nan, np.nan)
    lo = 0.0 if k == 0 else float(beta.ppf(alpha / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - alpha / 2, k + 1, n - k))
    return (lo, hi)


def fmt_share(k: int, n: int) -> str:
    if n == 0:
        return "0/0"
    lo, hi = clopper_pearson(k, n)
    return f"{k}/{n} = {k / n:.2f} [{lo:.2f}, {hi:.2f}]"


def f1_counts(call: np.ndarray, gold: np.ndarray) -> dict[str, float]:
    call, gold = call.astype(bool), gold.astype(bool)
    tp, fp, fn = int((call & gold).sum()), int((call & ~gold).sum()), int((~call & gold).sum())
    f1 = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else np.nan
    return {"tp": tp, "fp": fp, "fn": fn, "f1": f1}


def permutation_null(
    score: np.ndarray,
    flag: np.ndarray,
    groups: np.ndarray,
    rng: np.random.Generator,
    n_perm: int = N_PERM,
) -> tuple[np.ndarray, np.ndarray]:
    """Null draws of sum(score[flag]) with the flag shuffled within each group, and the
    observed sums. score: [N] or [N, K]; returns [n_perm, K] and [K]. Every column of a
    draw uses the same shuffled flag."""
    score = score.reshape(len(flag), -1).astype(np.float64)
    null = np.zeros((n_perm, score.shape[1]))
    for g in np.unique(groups):
        idx = np.flatnonzero(groups == g)
        row = flag[idx].astype(np.float64)
        for start in range(0, n_perm, PERM_CHUNK):
            stop = min(start + PERM_CHUNK, n_perm)
            tiled = np.tile(row, (stop - start, 1))
            null[start:stop] += rng.permuted(tiled, axis=1) @ score[idx]
    return null, score[flag].sum(axis=0)


def p_value(null: np.ndarray, observed: float, greater: bool) -> float:
    """One-sided permutation p with the observed value counted as one draw."""
    hits = (null >= observed - 1e-9) if greater else (null <= observed + 1e-9)
    return float((1 + hits.sum()) / (1 + len(null)))


def holm(p: np.ndarray) -> np.ndarray:
    """Holm-adjusted p values, in the input order."""
    order = np.argsort(p)
    m = len(p)
    adjusted = np.maximum.accumulate((m - np.arange(m)) * p[order]).clip(max=1.0)
    out = np.empty(m)
    out[order] = adjusted
    return out


def boot_f1(call: np.ndarray, gold: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """[B, ...] F1 per bootstrap draw. call: [N, ...] bool whose last axis is the class
    axis of gold [N, C]; weights: [B, N] multinomial exam counts."""
    n = len(gold)
    g = gold.reshape(n, *([1] * (call.ndim - 2)), gold.shape[1]).astype(bool)
    tp = weights @ (call & g).reshape(n, -1)
    fp = weights @ (call & ~g).reshape(n, -1)
    fn = weights @ (~call & g).reshape(n, -1)
    with np.errstate(invalid="ignore"):
        out = 2 * tp / (2 * tp + fp + fn)
    return out.reshape(len(weights), *call.shape[1:])


def reader_tables(
    seeds: Seeds, ann: dict[str, pd.DataFrame], rng: np.random.Generator, n_perm: int = N_PERM
) -> dict[str, pd.DataFrame]:
    gold = seeds.gold
    n = len(gold)

    rows = []
    for reader in READERS:
        r = ann[reader].to_numpy()
        for c, name in enumerate(CLASSES):
            rows.append({"reader": reader, "class": name, **f1_counts(r[:, c], gold[:, c])})
    for s, run in enumerate(seeds.names):
        for c, name in enumerate(CLASSES):
            counts = f1_counts(seeds.calls[s, :, c], gold[:, c])
            rows.append({"reader": f"model {run}", "class": name, **counts})
    agreement = pd.DataFrame(rows)

    weights = rng.multinomial(n, np.full(n, 1 / n), size=N_BOOT).astype(np.float64)
    model_boot = np.nanmean(boot_f1(np.moveaxis(seeds.calls, 0, 1), gold, weights), axis=1)
    model_point = (
        agreement[agreement.reader.str.startswith("model")]
        .groupby("class")
        .f1.mean()
        .reindex(list(CLASSES))
        .to_numpy()
    )
    diffs = []
    for reader in (*TRAINEES, "dnn"):
        r = ann[reader].to_numpy().astype(bool)
        rb = boot_f1(r, gold, weights)
        point = np.array([f1_counts(r[:, c], gold[:, c])["f1"] for c in range(len(CLASSES))])
        for name, d_point, d in (
            *zip(CLASSES, model_point - point, (model_boot - rb).T, strict=True),
            ("macro", model_point.mean() - point.mean(), model_boot.mean(1) - rb.mean(1)),
        ):
            diffs.append(
                {
                    "reader": reader,
                    "class": name,
                    "model_minus_reader_f1": float(d_point),
                    "ci_lo": float(np.nanpercentile(d, 2.5)),
                    "ci_hi": float(np.nanpercentile(d, 97.5)),
                }
            )
    f1_diff = pd.DataFrame(diffs)
    disagreement = disagreement_table(seeds, ann, rng, n_perm)
    return {"agreement": agreement, "f1_diff": f1_diff, "disagreement": disagreement}


def strata_row(
    stratum: str,
    name: str,
    flag: np.ndarray,
    gold: np.ndarray,
    scores: np.ndarray,
    null: np.ndarray,
    obs: np.ndarray,
    free: np.ndarray,
) -> dict:
    """One row of the disagreement table. scores: [N, 4] as in ``disagreement_table``."""
    m = int(flag.sum())
    p = p_value(null[:, 0], obs[0], True)
    return {
        "stratum": stratum,
        "class": name,
        "exams_in": m,
        "gold_pos_in": int((flag & (gold == 1)).sum()),
        "errors_in": int(obs[0]),
        "errors_out": int(scores[~flag, 0].sum()),
        "errors_null": float(null[:, 0].mean()),
        "p_errors": p,
        "p_errors_mc_se": float(np.sqrt(p * (1 - p) / len(null))),
        "p_errors_unconditional": p_value(free, obs[0], True),
        "exams_wrong_in": int(obs[1]),
        "exams_wrong_null": float(null[:, 1].mean()),
        "p_exams_wrong": p_value(null[:, 1], obs[1], True),
        "majority_wrong_in": int(obs[2]),
        "majority_wrong_null": float(null[:, 2].mean()),
        "p_majority_wrong": p_value(null[:, 2], obs[2], True),
        "margin_rank_in": obs[3] / m if m else np.nan,
        "margin_rank_out": float(scores[~flag, 3].mean()),
        "p_low_margin": p_value(null[:, 3], obs[3], False),
    }


def disagreement_table(
    seeds: Seeds, ann: dict[str, pd.DataFrame], rng: np.random.Generator, n_perm: int = N_PERM
) -> pd.DataFrame:
    """Errors and margins on the exams where the readers disagree, against a permutation of
    the disagreement flag within the gold label (and, for errors, among all exams).

    Scores per exam: wrong seeds (exam-seed errors), any seed wrong, majority wrong, and
    the mean over seeds of the margin rank. Pooled rows sum the per-class nulls, each drawn
    within class and gold label. p_holm: Holm over the per-class exam-seed tests."""
    gold = seeds.gold
    n, n_seeds = len(gold), len(seeds.names)
    c1, c2 = (ann[k].to_numpy() for k in CARDIOLOGISTS)
    trainee_wrong = np.stack([ann[k].to_numpy() != gold for k in TRAINEES]).sum(axis=0)
    strata = {
        "cardiologists split": c1 != c2,
        "a trainee group differs from gold": trainee_wrong >= 1,
    }
    wrong = seeds.errors.sum(axis=0).astype(np.float64)
    ranks = np.abs(seeds.margins).argsort(axis=1).argsort(axis=1) / (n - 1)
    scores = np.stack([wrong, wrong >= 1, wrong * 2 > n_seeds, ranks.mean(axis=0)], axis=-1).astype(
        np.float64
    )
    keys = ("errors", "exams_any", "exams_majority", "margin")

    rows = []
    for stratum, flags in strata.items():
        pooled_null = np.zeros((n_perm, len(keys)))
        pooled_free = np.zeros(n_perm)
        for c, name in enumerate(CLASSES):
            flag, g = flags[:, c], gold[:, c]
            null, obs = permutation_null(scores[:, c], flag, g, rng, n_perm)
            free, _ = permutation_null(scores[:, c, 0], flag, np.zeros(n, dtype=int), rng, n_perm)
            pooled_null += null
            pooled_free += free[:, 0]
            rows.append(
                strata_row(stratum, name, flags[:, c], g, scores[:, c], null, obs, free[:, 0])
            )
        flat_flag, flat_gold = flags.reshape(-1), gold.reshape(-1)
        flat = scores.reshape(-1, len(keys))
        obs = flat[flat_flag].sum(axis=0)
        rows.append(
            strata_row(stratum, "pooled", flat_flag, flat_gold, flat, pooled_null, obs, pooled_free)
        )
    table = pd.DataFrame(rows)
    per_class = table["class"] != "pooled"
    table["p_holm"] = np.nan
    table.loc[per_class, "p_holm"] = holm(table.loc[per_class, "p_errors"].to_numpy())
    return table


def measured(ruler: pd.DataFrame, crit: Criterion) -> tuple[np.ndarray, np.ndarray]:
    x = ruler[crit.measure].to_numpy(dtype=np.float64)
    ok = np.isfinite(x)
    if crit.quality is not None:
        ok &= ruler[crit.quality].to_numpy(dtype=bool)
    return x, ok


def meets(x: float, crit: Criterion) -> bool:
    """The measurement is on the positive side of the main clinical line."""
    return bool(x < crit.main) if crit.positive_below else bool(x > crit.main)


def bucket(x: float, ok: bool, crit: Criterion, gold: bool) -> str:
    """Place one error on the measurement axis.

    ``at the lines``: between the lowest and highest line, or within the ruler's LUDB error
    of one. ``near``: within the LUDB gross-error limit of a line. ``far``: beyond it, on
    the side of the criterion that agrees with the gold label or with the model's call.
    """
    if not ok:
        return "unmeasured"
    lo, hi = min(v for v, _ in crit.lines), max(v for v, _ in crit.lines)
    if lo - crit.tol <= x <= hi + crit.tol:
        return "at the lines"
    if lo - crit.gross <= x <= hi + crit.gross:
        return "near"
    return BUCKETS[2] if meets(x, crit) == gold else BUCKETS[3]


def af_bucket(rr_nmad: float, p_amp: float) -> str:
    """Ruler cuts, not clinical: rr_nmad 0.07 (the ruler's regularity flag) and a P wave of
    at least 0.05 mV (the ruler's P flag)."""
    rhythm = "irregular RR" if rr_nmad >= 0.07 else "regular RR"
    p_wave = "P found" if np.isfinite(p_amp) and p_amp >= AF_P_AMP else "no P"
    return f"{rhythm}, {p_wave}"


def edges_for(crit: Criterion) -> np.ndarray:
    grid = np.arange(crit.lo, crit.hi + crit.step / 2, crit.step)
    lines = [v for v, _ in crit.lines]
    return np.unique(np.concatenate([[-np.inf], grid, lines, [np.inf]]))


def curve(x: np.ndarray, ok: np.ndarray, edges: np.ndarray, seeds: Seeds, c: int) -> pd.DataFrame:
    rows = []
    for a, b in itertools.pairwise(edges):
        sel = ok & (x >= a) & (x < b)
        k_seeds = seeds.calls[:, sel, c].sum(axis=1)
        rows.append(
            {
                "bin": f"[{a:g}, {b:g})",
                "n": int(sel.sum()),
                "gold_k": int(seeds.gold[sel, c].sum()),
                "model_k": int(seeds.majority[sel, c].sum()),
                "seed_k_min": int(k_seeds.min()),
                "seed_k_max": int(k_seeds.max()),
            }
        )
    return pd.DataFrame(rows)


def fit_boundary(x: np.ndarray, y: np.ndarray, crit: Criterion) -> tuple[float, float]:
    """MLE of the logistic P(y) = expit(sign * (x - midpoint) / width): (midpoint, width).

    Two parameters, no plateau. On separable data the width goes to 0 and the midpoint is
    only placed within the gap between two exams; the tables show the width for this.
    """
    sign = -1.0 if crit.positive_below else 1.0

    def nll(theta: np.ndarray) -> float:
        z = sign * (x - theta[0]) / np.exp(theta[1])
        return float(np.sum(np.logaddexp(0.0, z) - y * z))

    res = minimize(
        nll,
        np.array([crit.main, np.log(crit.gross / 2)]),
        method="Nelder-Mead",
        options={"xatol": 1e-5, "fatol": 1e-9, "maxiter": 4000},
    )
    return float(res.x[0]), float(np.exp(res.x[1]))


def boundaries(
    x: np.ndarray,
    ok: np.ndarray,
    seeds: Seeds,
    c: int,
    crit: Criterion,
    rng: np.random.Generator,
    n_boot: int = N_BOOT_FIT,
) -> pd.DataFrame:
    """Logistic boundary of the gold label and of each seed's calls, fitted on the measured
    exams within ``3 * crit.gross`` of the main line, with a bootstrap of those exams."""
    window = ok & (np.abs(x - crit.main) <= 3 * crit.gross)
    xs = x[window]
    sources = {"gold": seeds.gold[window, c].astype(np.float64)}
    for s, run in enumerate(seeds.names):
        sources[f"model {run}"] = seeds.calls[s, window, c].astype(np.float64)
    idx = rng.integers(0, len(xs), size=(n_boot, len(xs)))
    rows = []
    for source, y in sources.items():
        mid, width = fit_boundary(xs, y, crit)
        boot = np.array([fit_boundary(xs[i], y[i], crit) for i in idx])
        rows.append(
            {
                "source": source,
                "n": len(xs),
                "positives": int(y.sum()),
                "midpoint": mid,
                "ci_lo": float(np.percentile(boot[:, 0], 2.5)),
                "ci_hi": float(np.percentile(boot[:, 0], 97.5)),
                "width": width,
                "width_boot_median": float(np.median(boot[:, 1])),
            }
        )
    return pd.DataFrame(rows)


def error_buckets(
    x: np.ndarray, ok: np.ndarray, seeds: Seeds, c: int, crit: Criterion
) -> pd.DataFrame:
    """Bucket counts of FP and FN: majority call (one per exam), exam-seed pairs, and the
    buckets of every gold negative (FP rows) or gold positive (FN rows) as base rate.
    ``*_meet``: how many of them the ruler places on the positive side of the main line."""
    g = seeds.gold[:, c].astype(bool)

    grouped = np.array([bucket(x[e], ok[e], crit, bool(g[e])) for e in range(len(g))])
    positive = np.array([ok[e] and meets(x[e], crit) for e in range(len(g))], dtype=bool)
    errors = (seeds.calls[:, :, c] != g).sum(axis=0)
    rows = []
    for kind, base in (("FP", ~g), ("FN", g)):
        wrong = errors * base
        counts = {"majority": wrong * 2 > len(seeds.names), "seed_pairs": wrong, "base": base}
        for name in BUCKETS:
            inside = grouped == name
            row: dict[str, str | int] = {"error": kind, "bucket": name}
            for group, weight in counts.items():
                row[f"{group}_k"] = int(weight[inside].sum())
                row[f"{group}_meet"] = int(weight[inside & positive].sum())
                row[f"{group}_n"] = int(weight.sum())
            rows.append(row)
    return pd.DataFrame(rows)


def error_listing(seeds: Seeds, ann: dict[str, pd.DataFrame], ruler: pd.DataFrame) -> pd.DataFrame:
    """One row per (class, exam) that at least one seed gets wrong."""
    rows = []
    wrong = seeds.errors.sum(axis=0)
    c1, c2 = (ann[k].to_numpy() for k in CARDIOLOGISTS)
    for c, name in enumerate(CLASSES):
        crit = CRITERIA.get(name)
        if crit is not None:
            x, ok = measured(ruler, crit)
        for e in np.flatnonzero(wrong[:, c]):
            gold = bool(seeds.gold[e, c])
            row = {
                "class": name,
                "exam": int(e),
                "error": "FN" if gold else "FP",
                "seeds_wrong": int(wrong[e, c]),
                "cardiologists_split": bool(c1[e, c] != c2[e, c]),
                "both_cardiologists_overruled": bool(c1[e, c] == c2[e, c] != gold),
                "trainees_wrong": sum(int(ann[k].iloc[e, c] != gold) for k in TRAINEES),
                "dnn_wrong": bool(ann["dnn"].iloc[e, c] != gold),
            }
            if crit is not None:
                row |= {
                    "measure": crit.measure,
                    "value": float(x[e]),
                    "bucket": bucket(x[e], ok[e], crit, gold),
                    "meets_criterion": bool(ok[e] and meets(x[e], crit)),
                }
            else:
                row |= {
                    "measure": "rr_nmad",
                    "value": float(ruler.rr_nmad.iloc[e]),
                    "bucket": af_bucket(ruler.rr_nmad.iloc[e], ruler.p_amp.iloc[e]),
                    "meets_criterion": None,
                }
            row["hr"] = float(ruler.hr.iloc[e])
            rows.append(row)
    return pd.DataFrame(rows)


def graph_hr_check(graph_h5: Path, ruler: pd.DataFrame, rng: np.random.Generator) -> dict:
    """Heart rate from the graph dataset's lead-II R peaks per exam id, against the ruler's
    heart rate of the raw row with the same index, and against a shuffled row order."""
    with h5py.File(graph_h5, "r") as f:
        fs = float(f.attrs["sampling_rate"])
        exam_ids = np.array([int(v) for v in f["exam_id"][()]])
        exam_index = f["graph_exam_index"][()]
        lead = f["graph_lead"][()]
        r_peak = f["graph_r_peak_sample"][()]
    hr = np.full(len(exam_ids), np.nan)
    for i in range(len(exam_ids)):
        peaks = np.sort(r_peak[(exam_index == i) & (lead == 1)])
        if len(peaks) >= 3:
            hr[i] = 60.0 * fs / np.diff(peaks).mean()
    graph_hr = pd.Series(hr, index=exam_ids).reindex(ruler.exam_id).to_numpy()
    ruler_hr = ruler.hr.to_numpy()
    d = np.abs(graph_hr - ruler_hr)
    shuffled = np.abs(graph_hr - rng.permutation(ruler_hr))
    return {
        "exams": int(np.isfinite(d).sum()),
        "within_3": float(np.nanmean(d <= 3)),
        "median": float(np.nanmedian(d)),
        "within_3_shuffled": float(np.nanmean(shuffled <= 3)),
        "median_shuffled": float(np.nanmedian(shuffled)),
    }


def md(frame: pd.DataFrame, floatfmt: str = ".3f") -> str:
    def cell(v: object) -> str:
        if isinstance(v, float):
            return "" if np.isnan(v) else format(v, floatfmt)
        return str(v)

    head = "| " + " | ".join(map(str, frame.columns)) + " |"
    rule = "|" + "---|" * len(frame.columns)
    body = ["| " + " | ".join(cell(v) for v in row) + " |" for row in frame.itertuples(index=False)]
    return "\n".join([head, rule, *body])


def checks_md(seeds: Seeds) -> str:
    f1 = ", ".join(f"{n} {v:.4f}" for n, v in zip(seeds.names, seeds.macro_f1, strict=True))
    return (
        "## Checks\n\n"
        f"- Alignment: for each seed the npz ids are the rows 0..{len(seeds.gold) - 1}, and the "
        f"npz labels equal gold_standard.csv in all {seeds.gold.size} cells, matched by class "
        "name.\n"
        "- Thresholds: each npz holds its checkpoint's stored thresholds, bit for bit.\n"
        f"- Macro F1 recomputed from each npz equals its codetest.json: {f1}; "
        f"mean {np.mean(seeds.macro_f1):.4f}."
    )


def write(out: Path, tables: dict[str, pd.DataFrame], text: str, name: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for key, frame in tables.items():
        frame.to_csv(out / f"{key}.csv", index=False)
    (out / f"{name}.md").write_text(text)


def share_cols(frame: pd.DataFrame, pairs: dict[str, tuple[str, str]]) -> pd.DataFrame:
    out = frame.copy()
    for col, (k, n) in pairs.items():
        out[col] = [fmt_share(int(a), int(b)) for a, b in zip(out[k], out[n], strict=True)]
    return out


def run_readers(args: argparse.Namespace) -> None:
    rng = np.random.default_rng(args.random_seed)
    ann = read_annotations(args.annotations)
    seeds = load_seeds(args.seed, ann["gold_standard"])
    t = reader_tables(seeds, ann, rng)

    ag = t["agreement"]
    who = ag.reader.where(~ag.reader.str.startswith("model"), "model (seed mean)")
    f1 = ag.assign(who=who).pivot_table(index="who", columns="class", values="f1")
    f1 = f1[list(CLASSES)].assign(macro=lambda d: d.mean(axis=1))
    f1 = f1.reindex([*READERS, "model (seed mean)"]).reset_index()
    model_rows = ag[ag.reader.str.startswith("model")]
    seed_range = model_rows.groupby("class").f1.agg(["min", "max"]).reindex(list(CLASSES))
    counts = ag.assign(cell=[f"{a}/{b}/{c}" for a, b, c in zip(ag.tp, ag.fp, ag.fn, strict=True)])
    counts = counts.pivot(index="reader", columns="class", values="cell")[list(CLASSES)]
    counts = counts.reindex(list(dict.fromkeys(ag.reader))).reset_index()
    diff = t["f1_diff"]
    diff = diff.assign(
        cell=[
            f"{p:+.3f} [{lo:+.3f}, {hi:+.3f}]"
            for p, lo, hi in zip(diff.model_minus_reader_f1, diff.ci_lo, diff.ci_hi, strict=True)
        ]
    )
    diff = diff.pivot(index="reader", columns="class", values="cell")[[*CLASSES, "macro"]]
    diff = diff.reindex([*TRAINEES, "dnn"]).reset_index()
    c1, c2, gold = (ann[k].to_numpy() for k in (*CARDIOLOGISTS, "gold_standard"))
    overruled = [f"exam {e} {CLASSES[c]}" for e, c in np.argwhere((c1 == c2) & (c1 != gold))]
    text = "\n\n".join(
        [
            "# CODE-Test: model errors against reader disagreement",
            checks_md(seeds),
            "## F1 against the gold standard\n\nWhere cardiologist1 and cardiologist2 agree, "
            "the gold standard is their common call, except in the cells where the third "
            f"cardiologist overruled both ({len(overruled)}: {', '.join(overruled)}). Each "
            "of them errs only on the split cells and those cells, so their F1 records whom the "
            "third cardiologist sided with; it is context, not a reader comparison. dnn: the "
            "network of Ribeiro et al. 2020 (release dnn.csv).\n\n" + md(f1),
            "Model F1, range over seeds: "
            + ", ".join(f"{c} {r['min']:.3f}-{r['max']:.3f}" for c, r in seed_range.iterrows()),
            "## TP/FP/FN against the gold standard\n\n" + md(counts),
            "## Model F1 (seed mean) minus reader F1, 95% paired bootstrap interval over exams "
            f"({N_BOOT} draws), readers independent of the gold standard\n\n" + md(diff),
            "## Errors and low-margin calls on the disagreement exams\n\n"
            "cardiologists split: cardiologist1 != cardiologist2. a trainee group differs from "
            "gold: at least one of the three trainee groups. errors: exam-seed pairs over "
            f"{len(seeds.names)} seeds. *_null: the mean under the permutation. p: one-sided, "
            f"{N_PERM} permutations of the stratum flag among exams with the same gold label, "
            "or among all exams (unconditional); p_errors_mc_se: its Monte Carlo standard "
            "error; p_holm: Holm over the 12 per-class p_errors. exams_wrong: exams that at "
            "least one seed gets wrong; majority_wrong: exams that most seeds get wrong. "
            "margin_rank: rank of |logit - logit(threshold)| among the 827 exams, 0 = lowest, "
            "mean over seeds; p_low_margin tests a lower rank in the stratum. pooled: the sums "
            "over classes, permuted within class and gold label.\n\n"
            + md(t["disagreement"], ".3g"),
        ]
    )
    write(args.out, t, text + "\n", "readers")
    print(text)


def run_ruler(args: argparse.Namespace) -> None:
    rng = np.random.default_rng(args.random_seed)
    ann = read_annotations(args.annotations)
    seeds = load_seeds(args.seed, ann["gold_standard"])
    ruler = pd.read_csv(args.ruler_csv)
    if not np.array_equal(ruler.exam_id.to_numpy(), np.arange(len(seeds.gold))):
        raise ValueError(f"{args.ruler_csv}: exam_id is not the rows 0..{len(seeds.gold) - 1}")
    hr = graph_hr_check(args.graph_h5, ruler, rng)

    curves, bounds, buckets = [], [], []
    sections = [
        "# CODE-Test: model calls and errors against ruler measurements",
        checks_md(seeds)
        + "\n- Row order against the signal: the lead-II heart rate from the graph dataset's R "
        "peaks, per exam id, is within 3 bpm of the ruler's heart rate of the raw row with the "
        f"same index in {hr['within_3']:.3f} of {hr['exams']} exams (median |diff| "
        f"{hr['median']:.2f} bpm); against a shuffled row order, {hr['within_3_shuffled']:.3f} "
        f"(median {hr['median_shuffled']:.1f} bpm).",
    ]
    curve_cols = {"gold": ("gold_k", "n"), "model": ("model_k", "n")}

    def curve_md(frame: pd.DataFrame) -> str:
        show = share_cols(frame, curve_cols)
        show["seeds_k"] = [
            f"{a}-{b}" for a, b in zip(frame.seed_k_min, frame.seed_k_max, strict=True)
        ]
        return md(show[["bin", "n", "gold", "model", "seeds_k"]])

    ruler["hr_spread_ok"] = ruler.hr_spread <= HR_SPREAD_MAX
    variants = [(name, CRITERIA[name]) for name in CLASSES if name != "AF"]
    for name in ("SB", "ST"):
        variants.append((name, replace(CRITERIA[name], quality="hr_spread_ok")))
    for name, crit in variants:
        c = CLASSES.index(name)
        x, ok = measured(ruler, crit)
        rule = f"rows with {crit.quality}" if crit.quality else "every finite value"
        cu = curve(x, ok, edges_for(crit), seeds, c)
        bo = boundaries(x, ok, seeds, c, crit, rng)
        bu = error_buckets(x, ok, seeds, c, crit)
        curves.append(cu.assign(cls=name, rule=rule))
        bounds.append(bo.assign(cls=name, rule=rule))
        buckets.append(bu.assign(cls=name, rule=rule))
        bshow = bo.assign(
            ci=[f"[{a:.1f}, {b:.1f}]" for a, b in zip(bo.ci_lo, bo.ci_hi, strict=True)]
        )
        eshow = share_cols(bu, {"base": ("base_k", "base_n")})
        for col, group in (("majority", "majority"), ("exam_seed", "seed_pairs")):
            eshow[col] = [
                f"{k}/{n} ({m})"
                for k, m, n in zip(
                    bu[f"{group}_k"], bu[f"{group}_meet"], bu[f"{group}_n"], strict=True
                )
            ]
        eshow["base"] = [f"{b} ({m})" for b, m in zip(eshow.base, bu.base_meet, strict=True)]
        lines = "; ".join(f"{v:g} {crit.unit} ({src})" for v, src in crit.lines)
        spread_note = (
            f"\n\nhr_spread_ok: the per-lead heart rates differ by at most {HR_SPREAD_MAX:g} bpm. "
            "The main rows use every finite heart rate; that choice was made after seeing that "
            "the spread rule drops 8 of the 16 SB positives, so both are shown."
            if crit.measure == "hr"
            else ""
        )
        side = "below" if crit.positive_below else "above"
        g = seeds.gold[:, c] == 1
        sections.append(
            f"## {name}: {crit.measure} ({crit.unit}), {rule}\n\n"
            f"Criterion: {side} {crit.main:g} {crit.unit}. Lines: {lines}. Measured: "
            f"{int(ok.sum())} of {len(ok)} exams, {int(ok[g].sum())} of {int(g.sum())} gold "
            f"positives. Band at the lines: the lines +- {crit.tol:g} {crit.unit} (ruler LUDB "
            f"90th-percentile error); near: +- {crit.gross:g} {crit.unit} (gross-error limit)."
            f"{spread_note}\n\n"
            "Share called. gold: gold-standard positives; model: majority of the seeds; k/n = "
            "share [Clopper-Pearson 95%]; seeds_k: range of k over the seeds.\n\n"
            + curve_md(cu)
            + "\n\nObservational boundary: logistic P = expit(+-(x - midpoint) / width), MLE on "
            f"the measured exams within {3 * crit.gross:g} {crit.unit} of {crit.main:g}, 95% "
            f"interval from {N_BOOT_FIT} bootstrap draws of those exams. A width near 0 means "
            "the calls separate perfectly and the midpoint is only placed within a gap.\n\n"
            + md(
                bshow[["source", "n", "positives", "midpoint", "ci", "width", "width_boot_median"]],
                ".2f",
            )
            + "\n\nWhere the errors sit. majority: one call per exam; exam_seed: exam-seed "
            "pairs; base: the same buckets over every gold negative (FP rows) or gold positive "
            f"(FN rows). In brackets: how many the ruler puts {side} {crit.main:g} {crit.unit}."
            "\n\n" + md(eshow[["error", "bucket", "majority", "exam_seed", "base"]])
        )

    c = CLASSES.index("AF")
    rr = ruler.rr_nmad.to_numpy(dtype=np.float64)
    af_cu = curve(rr, np.isfinite(rr), np.array(AF_RR_EDGES), seeds, c)
    curves.append(af_cu.assign(cls="AF"))
    af = pd.DataFrame(
        {
            "bucket": [af_bucket(a, b) for a, b in zip(ruler.rr_nmad, ruler.p_amp, strict=True)],
            "gold_k": seeds.gold[:, c],
            "model_k": seeds.majority[:, c].astype(int),
        }
    )
    af_tab = af.groupby("bucket").agg(
        n=("gold_k", "size"), gold_k=("gold_k", "sum"), model_k=("model_k", "sum")
    )
    af_tab = af_tab.reset_index()
    sections.append(
        "## AF: R-R irregularity (rr_nmad) and the P wave\n\n"
        "No source in literature.md gives a numeric AF threshold (ESC-2024 3.1; SVT-2015 Table "
        "3; CODE-2020's SDNN > 646 has no unit). The cuts below are the ruler's own flags "
        f"(rr_nmad 0.07, P amplitude {AF_P_AMP} mV), not clinical lines.\n\n"
        + curve_md(af_cu)
        + "\n\n"
        + md(share_cols(af_tab, curve_cols)[["bucket", "n", "gold", "model"]])
    )

    errors = error_listing(seeds, ann, ruler)
    sections.append(
        "## Every error\n\nOne row per class and exam that at least one seed gets wrong. "
        "trainees_wrong: how many of the three trainee groups differ from gold there.\n\n"
        + md(errors, ".4g")
    )
    tables = {
        "ruler_curves": pd.concat(curves),
        "ruler_boundaries": pd.concat(bounds),
        "ruler_error_buckets": pd.concat(buckets),
        "ruler_af_buckets": af_tab,
        "errors": errors,
    }
    text = "\n\n".join(sections)
    write(args.out, tables, text + "\n", "ruler")
    print(text)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("readers", "ruler"):
        s = sub.add_parser(name)
        s.add_argument(
            "--seed",
            nargs=2,
            type=Path,
            action="append",
            required=True,
            metavar=("NPZ", "CKPT"),
            help="codetest.npz from evaluate (codetest.json beside it) and its checkpoint; "
            "once per seed",
        )
        s.add_argument("--annotations", type=Path, required=True, help="release annotations/")
        s.add_argument("--out", type=Path, required=True)
        s.add_argument("--random-seed", type=int, default=0)
        if name == "ruler":
            s.add_argument("--ruler-csv", type=Path, required=True, help="ruler_landmarks.py CSV")
            s.add_argument(
                "--graph-h5", type=Path, required=True, help="CODE-Test graph dataset (row check)"
            )
    args = p.parse_args()
    args.seed = [tuple(pair) for pair in args.seed]
    (run_readers if args.cmd == "readers" else run_ruler)(args)


if __name__ == "__main__":
    main()
