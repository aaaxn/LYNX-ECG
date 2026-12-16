"""Visibility chords: edges of a beat graph that skip at least one node.

Chord sets join two delineated regions of the beat (:data:`CHORD_SETS`); each comes
with a count-matched random set drawn from the beat's other chords.
"""

from __future__ import annotations

import numpy as np

from explain.timeline import ExamTimeline

REGIONS = ("pr", "qrs", "t")
CHORD_SETS = {"pr_qrs": ("pr", "qrs"), "qrs_qrs": ("qrs", "qrs"), "qrs_t": ("qrs", "t")}


def node_regions(timeline: ExamTimeline, marks: np.ndarray) -> list[np.ndarray]:
    """Per beat, the region code of each node: 0 PR, 1 QRS, 2 T, -1 none. Only
    beats with all five landmarks get codes."""
    out = []
    for beat, m in zip(timeline.beats, marks, strict=True):
        code = np.full(beat.node_pos.size, -1)
        if np.all(np.isfinite(m)):
            pos = beat.node_pos
            code[(pos >= m[3]) & (pos <= m[4])] = 2
            code[(pos >= m[0]) & (pos <= m[1])] = 0
            code[(pos >= m[1]) & (pos <= m[2])] = 1
        out.append(code)
    return out


def chord_sets(
    timeline: ExamTimeline, codes: list[np.ndarray], rng: np.random.Generator
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], np.ndarray]:
    """Exam-level edge indices (beats in timeline order) of each chord set, of its
    count-matched random set from the other chords of the same beat, and of all chords."""
    sets: dict[str, list[np.ndarray]] = {name: [] for name in CHORD_SETS}
    sets_random: dict[str, list[np.ndarray]] = {name: [] for name in CHORD_SETS}
    every = []
    offset = 0
    for beat, code in zip(timeline.beats, codes, strict=True):
        src, dst = beat.edge_index
        chord = dst - src > 1
        every.append(np.flatnonzero(chord) + offset)
        for name, (a, b) in CHORD_SETS.items():
            hit = chord & (code[src] == REGIONS.index(a)) & (code[dst] == REGIONS.index(b))
            sets[name].append(np.flatnonzero(hit) + offset)
            pool = np.flatnonzero(chord & ~hit)
            take = min(int(hit.sum()), pool.size)
            sets_random[name].append(rng.choice(pool, size=take, replace=False) + offset)
        offset += src.size
    join = lambda parts: np.concatenate(parts) if parts else np.zeros(0, dtype=int)  # noqa: E731
    return (
        {k: join(v) for k, v in sets.items()},
        {k: join(v) for k, v in sets_random.items()},
        join(every),
    )
