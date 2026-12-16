"""Checks that would catch a silent failure in the explain_audit.py and ig_region_lift.py outputs.

For each seed: the checkpoint the report names against the list given, the intact
logits of the same exam across audit directories, non-finite logits, interventions
that left every logit unchanged, the size of each random control against its
target, the efficiency of the regional Shapley values, the interaction matrices, and
that the random-weight reports differ from the trained ones. Prints one line per check.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

from cli.run_arguments import seed_path_type

UNCHANGED = 1e-6


def kind(name: str) -> str:
    """Collapse numbered variants (``shuffled_3``, ``pr_ms_200:fixed``) into one kind."""
    return re.sub(r"\d+(\.\d+)?", "#", name)


def scored_items(exam: dict) -> dict[str, np.ndarray]:
    items = {}
    for group in (
        "interventions",
        "diastolic",
        "segments",
        "chords",
        "region_controls",
        "grafts",
        "pwave",
        "ruler",
        "morphology",
        "prrate",
        "sinus",
    ):
        for name, v in exam.get(group, {}).items():
            items[f"{group}/{name}"] = np.asarray(v, dtype=float)
    for rule, game in exam.get("regions", {}).items():
        for state, v in game["state_logits"].items():
            if state != "intact":
                items[f"regions/{rule}:{state}"] = np.asarray(v, dtype=float)
    return items


def check_report(report: dict, expected: dict[int, str]) -> list[str]:
    seed, out = report["seed"], []
    ok = Path(report["checkpoint_path"]).resolve() == Path(expected[seed]).resolve()
    out.append(f"checkpoint: {'ok' if ok else 'WRONG'} {report['checkpoint_path']}")
    exams = report["exams"]
    nonfinite = 0
    unchanged: dict[str, list[bool]] = {}
    for e in exams:
        intact = np.asarray(e["intact_logits"], dtype=float)
        nonfinite += int(~np.isfinite(intact).all())
        for name, v in scored_items(e).items():
            nonfinite += int(~np.isfinite(v).all())
            unchanged.setdefault(kind(name), []).append(bool(np.abs(v - intact).max() < UNCHANGED))
    out.append(f"non-finite logit vectors: {nonfinite}")
    shares = {k: float(np.mean(v)) for k, v in unchanged.items()}
    worst = sorted(shares.items(), key=lambda kv: -kv[1])[:6]
    out.append(
        f"item kinds: {len(shares)}; kinds unchanged on every exam: "
        f"{[k for k, s in shares.items() if s == 1.0]}; largest unchanged shares: "
        + ", ".join(f"{k} {s:.3f}" for k, s in worst)
    )
    mismatch = checked = contiguous = short_runs = 0
    for e in exams:
        meta = e.get("meta", {}).get("regions")
        if meta:
            nodes = meta["beat_complete:region_nodes"]
            for i, region in enumerate(("pr", "qrs", "t")):
                if f"contiguous:{region}:nodes" in meta:
                    short_runs += 1
                    contiguous += meta[f"contiguous:{region}:nodes"] != nodes[i]
                if f"random:{region}:nodes" in meta:
                    checked += 1
                    mismatch += meta[f"random:{region}:nodes"] != nodes[i]
        chords = e.get("meta", {}).get("chords")
        if chords:
            for name in ("pr_qrs", "qrs_qrs", "qrs_t"):
                if chords[f"{name}:edges"]:
                    checked += 1
                    mismatch += chords[f"{name}:random_edges"] != chords[f"{name}:edges"]
    out.append(f"random controls with a size other than their target: {mismatch} of {checked}")
    out.append(
        f"contiguous controls shorter than their region (no run of that length outside it in a "
        f"beat): {contiguous} of {short_runs}"
    )
    worst_eff = 0.0
    for e in exams:
        game = e.get("regions", {}).get("beat_complete")
        if game and game["shapley_logit"][0] is not None:
            states = game["state_logits"]
            for c, contrib in enumerate(game["shapley_logit"]):
                total = states["intact"][c] - states["pr+qrs+t"][c]
                worst_eff = max(worst_eff, abs(sum(contrib.values()) - total))
    out.append(f"regional Shapley efficiency, max abs error: {worst_eff:.2e}")
    games = bad = 0
    for e in exams:
        game = e.get("interactions")
        if game:
            games += 1
            for key in ("pairs_logit", "pairs_prob", "territories_logit", "territories_prob"):
                v = np.asarray(game[key], dtype=float)
                finite = np.isfinite(v).all(axis=2)
                absent = ~finite.any(axis=1)
                off = ~np.eye(v.shape[0], dtype=bool) & ~absent[:, None] & ~absent[None, :]
                bad += int(
                    not finite[off].all()
                    or not np.allclose(v, v.transpose(1, 0, 2), equal_nan=True)
                )
    if games:
        out.append(
            f"interaction matrices non-finite between present players or not symmetric: {bad} of {4 * games}"
        )
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--runs", nargs="+", required=True, type=seed_path_type("SEED=CHECKPOINT"))
    p.add_argument("--audit-dirs", nargs="+", type=Path, required=True)
    p.add_argument("--ig-dir", type=Path, default=None)
    args = p.parse_args()
    expected = {r.seed: str(r.path) for r in args.runs}
    intact: dict[tuple[bool, int], dict[Path, dict[int, np.ndarray]]] = {}
    weights: dict[tuple[bool, int], np.ndarray] = {}
    for d in args.audit_dirs:
        for path in sorted(d.glob("*seed*.json")):
            report = json.loads(path.read_text())
            key = (bool(report["random_weights"]), report["seed"])
            print(f"## {path}")
            for line in check_report(report, expected):
                print("  " + line)
            by_exam = intact.setdefault(key, {}).setdefault(d, {})
            for e in report["exams"]:
                by_exam[e["exam_index"]] = np.asarray(e["intact_logits"], dtype=float)
            weights[key] = np.asarray(report["class_weight"], dtype=float)
    print("## across directories (shards of one directory joined)")
    for key, dirs in sorted(intact.items()):
        first = next(iter(dirs.values()))
        diff = max(
            float(np.abs(logits - first[i]).max())
            for exams in dirs.values()
            for i, logits in exams.items()
            if i in first
        )
        print(
            f"  {'random' if key[0] else 'trained'} seed {key[1]}: {len(dirs)} directories, "
            f"exams {len(first)}, intact logits max abs difference {diff:.2e}"
        )
    for seed in sorted({s for _, s in intact}):
        if (True, seed) in intact and (False, seed) in intact:
            dw = float(np.abs(weights[(True, seed)] - weights[(False, seed)]).max())
            rand = next(iter(intact[(True, seed)].values()))
            trained = next(iter(intact[(False, seed)].values()))
            dl = float(
                np.median([np.abs(rand[i] - trained[i]).mean() for i in rand if i in trained])
            )
            print(
                f"  seed {seed}: random vs trained class weights max abs difference {dw:.3f}, "
                f"median abs logit difference {dl:.3f}"
            )
    if args.ig_dir is not None:
        print("## IG")
        for path in sorted(args.ig_dir.glob("*.json")):
            par = json.loads(path.read_text())["parameters"]
            want_random = path.name.startswith("random")
            ok = Path(par["checkpoint"]).resolve() == Path(expected[par["seed"]]).resolve()
            print(
                f"  {path.name}: checkpoint {'ok' if ok else 'WRONG'}, random_weights "
                f"{par['random_weights']} ({'ok' if par['random_weights'] == want_random else 'WRONG'}), "
                f"baseline {par['ig_baseline']}"
            )


if __name__ == "__main__":
    main()
