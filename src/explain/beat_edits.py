"""Timing and morphology edits of an exam timeline.

Each edit returns a new :class:`~explain.timeline.ExamTimeline`; the model inputs
come from it through :func:`explain.timeline.to_data`. Sequence edits act on the
interior beats of each lead and leave its first and last beat, which the record
edges cut, in place.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from itertools import pairwise

import numpy as np

from dataset.beats import BoundaryType
from dataset.graph_ops import build_visibility_graph
from explain.timeline import (
    Beat,
    ExamTimeline,
    lay_out,
    refill_support_nodes,
    scale_beat,
    warp_beat,
)

LANDMARKS = ("p_onset", "qrs_onset", "qrs_offset", "t_onset", "t_offset")
REGION_BOUNDS = {"pr": (0, 1), "qrs": (1, 2), "t": (3, 4)}
MIN_REST_S = 0.02


def lead_groups(timeline: ExamTimeline) -> dict[int, list[int]]:
    groups: dict[int, list[int]] = {}
    for k, beat in enumerate(timeline.beats):
        groups.setdefault(beat.lead, []).append(k)
    return groups


def interior(beat: Beat) -> bool:
    return beat.boundary == BoundaryType.MIDDLE


def lead_median_span(timeline: ExamTimeline, idx: list[int]) -> float:
    spans = [timeline.beats[k].span for k in idx if interior(timeline.beats[k])]
    return float(np.median(spans if spans else [timeline.beats[k].span for k in idx]))


def shuffled(timeline: ExamTimeline, rng: np.random.Generator) -> ExamTimeline:
    """Interior beats of each lead in a random order."""
    beats = list(timeline.beats)
    for idx in lead_groups(timeline).values():
        inner = [k for k in idx if interior(timeline.beats[k])]
        for k, src in zip(inner, rng.permutation(inner).tolist(), strict=True):
            beats[k] = timeline.beats[src]
    return timeline.with_beats(lay_out(beats, timeline.beats))


def template_index(timeline: ExamTimeline, idx: list[int]) -> int:
    """The interior beat of a lead closest to the lead's median interior span."""
    med = lead_median_span(timeline, idx)
    candidates = [k for k in idx if interior(timeline.beats[k])] or idx
    return min(candidates, key=lambda k: (abs(timeline.beats[k].span - med), k))


def template(timeline: ExamTimeline, *, keep_rr: bool) -> ExamTimeline:
    """Every interior beat of a lead replaced by a copy of its template beat.

    With ``keep_rr`` each copy is stretched to the span of the beat it replaces,
    so the R-R sequence of the lead stays close to the stored one.
    """
    beats = list(timeline.beats)
    for idx in lead_groups(timeline).values():
        tpl = timeline.beats[template_index(timeline, idx)]
        for k in idx:
            beat = timeline.beats[k]
            if interior(beat):
                beats[k] = scale_beat(tpl, beat.span / tpl.span) if keep_rr else tpl
    return timeline.with_beats(lay_out(beats, timeline.beats))


def _set_rr(timeline: ExamTimeline, ratios: np.ndarray | None) -> ExamTimeline:
    beats = list(timeline.beats)
    for idx in lead_groups(timeline).values():
        med = lead_median_span(timeline, idx)
        for k in idx:
            beat = timeline.beats[k]
            if interior(beat):
                span = med if ratios is None else ratios[beat.index] * med
                beats[k] = scale_beat(beat, span / beat.span)
    return timeline.with_beats(lay_out(beats, timeline.beats))


def rr_regularized(timeline: ExamTimeline) -> ExamTimeline:
    """Every interior beat stretched to its lead's median interior span."""
    return _set_rr(timeline, None)


def rr_irregularized(
    timeline: ExamTimeline, ratios: np.ndarray, rng: np.random.Generator
) -> ExamTimeline:
    """Interior spans set to ``ratio * lead median``, one ratio per beat index drawn
    from ``ratios`` and shared by all leads."""
    max_index = max(b.index for b in timeline.beats) + 1
    ratio = rng.choice(ratios, size=max_index, replace=True)
    return _set_rr(timeline, ratio)


def uniform_rate(timeline: ExamTimeline, factor: float, *, rebuild: bool = False) -> ExamTimeline:
    """Every beat and every gap between beats stretched by ``factor``.

    ``factor`` is the measured over the imposed heart rate. PR, QRS and QT stretch
    with it. With ``rebuild`` each beat gets the build's gap rule and a rebuilt
    visibility graph (:func:`~explain.timeline.refill_support_nodes`).
    """
    beats = [scale_beat(b, factor) for b in timeline.beats]
    if rebuild:
        beats = [refill_support_nodes(b, timeline.max_gap_samples) for b in beats]
    return timeline.with_beats(lay_out(beats, timeline.beats, gap_scale=factor))


@dataclass(frozen=True)
class EditResult:
    """An edited timeline and the share of the beats the edit asked for that it
    could not edit (they keep their stored shape). Edits that move landmarks also
    give the beat-local ``landmarks`` of the edited timeline."""

    timeline: ExamTimeline
    unchanged_fraction: float
    landmarks: np.ndarray | None = None


def _p_to_t_bounds(landmarks: np.ndarray, beat: Beat, fs: float) -> tuple[float, float]:
    """Beat-local (P onset, T offset) in samples.

    Without both landmarks in order around the R peak, a fixed core from 0.25 s
    before to 0.45 s after the R peak stands in, as in the paper.
    """
    p_onset, t_offset = landmarks[0], landmarks[4]
    if (
        np.isfinite(p_onset)
        and np.isfinite(t_offset)
        and 0.0 <= p_onset < beat.r_local < t_offset <= beat.span
    ):
        return float(p_onset), float(t_offset)
    return max(0.0, beat.r_local - 0.25 * fs), min(beat.span, beat.r_local + 0.45 * fs)


def interval_preserving_rate(
    timeline: ExamTimeline, landmarks: np.ndarray, factor: float, *, rebuild: bool = True
) -> EditResult:
    """Every beat's span scaled by ``factor`` through its time outside P onset to T
    offset only, so PR, QRS and QT keep their durations.

    A beat whose outside part would fall below ``MIN_REST_S`` (or below what it
    has) keeps its shape. With ``rebuild`` each changed beat gets the build's gap
    rule and a rebuilt visibility graph (:func:`~explain.timeline.refill_support_nodes`).
    The result's ``landmarks`` are every column of ``landmarks`` moved with its beat.
    """
    fs = timeline.fs
    beats = list(timeline.beats)
    kept = n_inner = 0
    moved = np.array(landmarks, dtype=np.float64, copy=True)
    for k_beat, (beat, marks) in enumerate(zip(timeline.beats, landmarks, strict=True)):
        n_inner += interior(beat)
        start, end = _p_to_t_bounds(marks, beat, fs)
        rest = start + (beat.span - end)
        new_rest = rest + beat.span * (factor - 1.0)
        if factor == 1.0:
            continue
        if rest <= 0 or new_rest < min(MIN_REST_S * fs, rest):
            kept += interior(beat)
            continue
        k = new_rest / rest
        pre = start * k
        new_end = pre + (end - start)
        knots = [0.0, start, end, beat.span]
        new_knots = [0.0, pre, new_end, new_end + (beat.span - end) * k]
        knots, new_knots = _drop_empty_pieces(knots, new_knots)
        moved[k_beat] = np.interp(marks, knots, new_knots)
        warped = warp_beat(beat, knots, new_knots)
        beats[k_beat] = (
            refill_support_nodes(warped, timeline.max_gap_samples) if rebuild else warped
        )
    return EditResult(
        timeline.with_beats(lay_out(beats, timeline.beats, gap_scale=factor)),
        kept / max(1, n_inner),
        moved,
    )


def _drop_empty_pieces(
    knots: list[float], new_knots: list[float]
) -> tuple[list[float], list[float]]:
    out_k, out_n = [knots[0]], [new_knots[0]]
    for a, b in zip(knots[1:], new_knots[1:], strict=True):
        if a > out_k[-1]:
            out_k.append(a)
            out_n.append(b)
    return out_k, out_n


def segment_duration(
    timeline: ExamTimeline,
    landmarks: np.ndarray,
    region: str,
    target_samples: Sequence[float] | float,
    *,
    rebuild: bool,
) -> EditResult:
    """Set the duration of one delineated region of every beat, leaving the beat's
    start, R peak and end, and so every R-R interval, where they are.

    ``region`` is ``pr`` (P onset to QRS onset), ``qrs`` or ``t``. ``target_samples``
    is the new duration, one value or one per beat. A region before the R peak
    grows or shrinks into the time before it, a region after the R peak into the
    time after it, and the QRS about the R peak on both sides. A beat without the
    region's landmarks, or whose remaining time would fall below ``MIN_REST_S``,
    keeps its shape. ``rebuild`` applies the build's gap rule and rebuilds the
    visibility graph of each changed beat; without it the beat keeps its nodes and
    edges and only node times change.
    """
    a, b = REGION_BOUNDS[region]
    rest = MIN_REST_S * timeline.fs
    targets = np.broadcast_to(np.asarray(target_samples, dtype=np.float64), len(timeline.beats))
    beats = list(timeline.beats)
    asked = kept = 0
    for i, (beat, marks, target) in enumerate(zip(timeline.beats, landmarks, targets, strict=True)):
        lo, hi = marks[a], marks[b]
        span, r = beat.span, beat.r_local
        if not (np.isfinite(lo) and np.isfinite(hi) and 0.0 < lo < hi < span):
            continue
        asked += 1
        if hi <= r:
            new_lo, new_hi = hi - target, hi
        elif lo >= r:
            new_lo, new_hi = lo, lo + target
        else:
            f = target / (hi - lo)
            new_lo, new_hi = r - f * (r - lo), r + f * (hi - r)
        if new_lo < min(rest, lo) or span - new_hi < min(rest, span - hi):
            kept += 1
            continue
        if lo < r < hi:
            knots, new_knots = [0.0, lo, r, hi, span], [0.0, new_lo, r, new_hi, span]
        else:
            knots, new_knots = [0.0, lo, hi, span], [0.0, new_lo, new_hi, span]
        warped = warp_beat(beat, knots, new_knots)
        beats[i] = refill_support_nodes(warped, timeline.max_gap_samples) if rebuild else warped
    return EditResult(timeline.with_beats(beats), kept / max(1, asked))


def p_shift(
    timeline: ExamTimeline,
    landmarks: np.ndarray,
    p_offset: np.ndarray,
    target_samples: Sequence[float] | float,
    *,
    rebuild: bool,
) -> EditResult:
    """Set the PR (P onset to QRS onset) of every beat by moving the P wave as one
    block, so that only the isoelectric PR segment (P offset to QRS onset) and the
    time before the P wave change length.

    ``landmarks`` give P onset (column 0) and QRS onset (column 1) and ``p_offset``
    the P offset, all beat-local samples. The P wave keeps its width and shape, and
    the QRS onset, R peak and beat ends stay. A beat without the three landmarks, whose
    time before the P wave would fall below ``MIN_REST_S``, or whose PR segment would
    fall below one sample, keeps its shape. ``rebuild`` as in :func:`segment_duration`.
    """
    fs = timeline.fs
    targets = np.broadcast_to(np.asarray(target_samples, dtype=np.float64), len(timeline.beats))
    beats = list(timeline.beats)
    asked = kept = 0
    rows = zip(timeline.beats, landmarks, p_offset, targets, strict=True)
    for i, (beat, marks, p_off, target) in enumerate(rows):
        p_on, qrs_on = marks[0], marks[1]
        if not (
            np.isfinite([p_on, p_off, qrs_on]).all() and 0.0 < p_on < p_off < qrs_on < beat.r_local
        ):
            continue
        asked += 1
        shift = target - (qrs_on - p_on)
        new_on, new_off = p_on - shift, p_off - shift
        if new_on < min(MIN_REST_S * fs, p_on) or qrs_on - new_off < 1.0:
            kept += 1
            continue
        knots = [0.0, p_on, p_off, qrs_on, beat.span]
        new_knots = [0.0, new_on, new_off, qrs_on, beat.span]
        warped = warp_beat(beat, *_drop_empty_pieces(knots, new_knots))
        beats[i] = refill_support_nodes(warped, timeline.max_gap_samples) if rebuild else warped
    return EditResult(timeline.with_beats(beats), kept / max(1, asked))


def t_shift(
    timeline: ExamTimeline,
    landmarks: np.ndarray,
    shift_samples: Sequence[float] | float,
    *,
    rebuild: bool,
) -> EditResult:
    """Move the T wave (T onset to T offset) of every beat later by ``shift_samples``
    (one value or one per beat; negative moves it earlier) as one block, so that only
    the ST segment (QRS offset to T onset) and the time after the T wave change length.

    The decoy of :func:`p_shift`: the same block move on the other side of the QRS.
    The QRS, R peak and beat ends stay. A beat without QRS offset, T onset and T offset
    in order after the R peak, whose time after the T wave would fall below
    ``MIN_REST_S``, or whose ST segment would fall below one sample, keeps its shape.
    ``rebuild`` as in :func:`segment_duration`.
    """
    fs = timeline.fs
    shifts = np.broadcast_to(np.asarray(shift_samples, dtype=np.float64), len(timeline.beats))
    beats = list(timeline.beats)
    asked = kept = 0
    for i, (beat, marks, shift) in enumerate(zip(timeline.beats, landmarks, shifts, strict=True)):
        qrs_off, t_on, t_off = marks[2], marks[3], marks[4]
        if not (
            np.isfinite([qrs_off, t_on, t_off, shift]).all()
            and beat.r_local < qrs_off < t_on < t_off < beat.span
        ):
            continue
        asked += 1
        new_on, new_off = t_on + shift, t_off + shift
        tail = beat.span - t_off
        if beat.span - new_off < min(MIN_REST_S * fs, tail) or new_on - qrs_off < 1.0:
            kept += 1
            continue
        knots = [0.0, qrs_off, t_on, t_off, beat.span]
        new_knots = [0.0, qrs_off, new_on, new_off, beat.span]
        warped = warp_beat(beat, *_drop_empty_pieces(knots, new_knots))
        beats[i] = refill_support_nodes(warped, timeline.max_gap_samples) if rebuild else warped
    return EditResult(timeline.with_beats(beats), kept / max(1, asked))


def collapse_extrema(
    timeline: ExamTimeline,
    bounds: np.ndarray,
    leads: Sequence[int],
    rel_tau: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Exam-local node masks of the extrema that a 1-D persistence simplification
    removes inside a window, and of each window's main peak.

    ``bounds`` ``[S, 2]`` are beat-local window ends; beats of other leads, or without
    both ends in order, are left out. The window's nodes are those strictly inside it;
    its extrema are the nodes above or below both neighbours in the beat, and its main
    peak is the node farthest from the line between the beat's amplitudes at the two
    ends. The simplification repeatedly takes the pair of consecutive remaining
    extrema with the smallest amplitude difference, neither the main peak, and
    removes both while that difference is below ``rel_tau`` times the window's
    peak-to-peak amplitude. Removing a peak with its neighbouring valley flattens a
    notch or a secondary peak and keeps the window ends and the main peak.
    """
    removed, main = [], []
    for beat, (lo, hi) in zip(timeline.beats, bounds, strict=True):
        n = beat.node_pos.size
        out, peak = np.zeros(n, dtype=bool), np.zeros(n, dtype=bool)
        removed.append(out)
        main.append(peak)
        if beat.lead not in leads or not (np.isfinite(lo) and np.isfinite(hi) and lo < hi):
            continue
        pos, amp = beat.node_pos, beat.amp.astype(np.float64)
        inside = np.flatnonzero((pos > lo) & (pos < hi))
        if inside.size == 0:
            continue
        ends = np.interp([lo, hi], pos, amp)
        offset = np.abs(amp[inside] - np.interp(pos[inside], [lo, hi], ends))
        top = int(inside[np.argmax(offset)])
        peak[top] = True
        window = np.concatenate([ends, amp[inside]])
        tau = rel_tau * float(window.max() - window.min())
        left, right = np.r_[amp[:1], amp[:-1]], np.r_[amp[1:], amp[-1:]]
        is_ext = ((amp > left) & (amp > right)) | ((amp < left) & (amp < right))
        ext = [int(i) for i in inside if is_ext[i]]
        while True:
            pairs = [
                (abs(amp[a] - amp[b]), j)
                for j, (a, b) in enumerate(pairwise(ext))
                if top not in (a, b)
            ]
            if not pairs:
                break
            gap, j = min(pairs)
            if gap >= tau:
                break
            out[ext[j]] = out[ext[j + 1]] = True
            del ext[j : j + 2]
    return np.concatenate(removed), np.concatenate(main)


def beats_with_two_maxima(
    timeline: ExamTimeline, bounds: np.ndarray, leads: Sequence[int]
) -> tuple[int, int]:
    """Beats of ``leads`` with both window ends in order (``bounds`` ``[S, 2]``), and
    how many of them have at least two nodes above both neighbours strictly inside
    the window."""
    beats = two = 0
    for beat, (lo, hi) in zip(timeline.beats, bounds, strict=True):
        if beat.lead not in leads or not (np.isfinite(lo) and np.isfinite(hi) and lo < hi):
            continue
        amp = beat.amp.astype(np.float64)
        left, right = np.r_[amp[:1], amp[:-1]], np.r_[amp[1:], amp[-1:]]
        inside = (beat.node_pos > lo) & (beat.node_pos < hi)
        beats += 1
        two += int(((amp > left) & (amp > right) & inside).sum() >= 2)
    return beats, two


def matched_window_nodes(
    timeline: ExamTimeline,
    bounds: np.ndarray,
    target: np.ndarray,
    protect: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, int]:
    """The node-count control of an edit that removes ``target`` nodes inside windows.

    In each beat, as many nodes strictly inside the beat's window (``bounds`` ``[S, 2]``)
    as ``target`` holds there, drawn at random from the window nodes outside
    ``target`` and ``protect``. Returns the exam-local mask and the number of nodes
    that could not be matched (beats with too few other nodes give all they have).
    """
    out, short, offset = np.zeros_like(target), 0, 0
    for beat, (lo, hi) in zip(timeline.beats, bounds, strict=True):
        n = beat.node_pos.size
        want = int(target[offset : offset + n].sum())
        if want:
            inside = (beat.node_pos > lo) & (beat.node_pos < hi)
            free = np.flatnonzero(
                inside & ~target[offset : offset + n] & ~protect[offset : offset + n]
            )
            pick = rng.choice(free, size=min(want, free.size), replace=False)
            out[offset + pick] = True
            short += want - pick.size
        offset += n
    return out, short


def window_nodes(
    timeline: ExamTimeline, bounds: np.ndarray, leads: Sequence[int] | None = None
) -> np.ndarray:
    """Exam-local mask of the nodes strictly inside each beat's window ``bounds`` ``[S, 2]``
    (beats of ``leads`` only; all leads when None). NaN bounds select nothing."""
    out = []
    for beat, (lo, hi) in zip(timeline.beats, bounds, strict=True):
        keep = leads is None or beat.lead in leads
        out.append(keep & (beat.node_pos > lo) & (beat.node_pos < hi))
    return np.concatenate(out)


def segment_amplitude(
    timeline: ExamTimeline, landmarks: np.ndarray, region: str, factor: float
) -> EditResult:
    """Scale the deflection of one delineated region of every beat by ``factor``.

    Inside the region each node amplitude moves to ``line + factor * (amp - line)``,
    where ``line`` joins the amplitudes at the region's two ends. Node times stay;
    the visibility graph is rebuilt, since it depends on the amplitudes.
    """
    a, b = REGION_BOUNDS[region]
    beats = list(timeline.beats)
    asked = 0
    for i, (beat, marks) in enumerate(zip(timeline.beats, landmarks, strict=True)):
        lo, hi = marks[a], marks[b]
        if not (np.isfinite(lo) and np.isfinite(hi) and lo < hi):
            continue
        asked += 1
        pos = beat.node_pos
        amp = beat.amp.astype(np.float64)
        ends = np.interp([lo, hi], pos, amp)
        line = np.interp(pos, [lo, hi], ends)
        inside = (pos >= lo) & (pos <= hi)
        new_amp = np.where(inside, line + factor * (amp - line), amp).astype(np.float32)
        beats[i] = replace(
            beat, amp=new_amp, edge_index=build_visibility_graph(new_amp.astype(np.float64))
        )
    return EditResult(timeline.with_beats(beats), 0.0 if asked else 1.0)


def beat_landmarks(records: Sequence, timeline: ExamTimeline) -> np.ndarray:
    """Beat-local landmark samples ``[S, 5]`` from Prominence delineation records of
    one exam, NaN where delineation did not return a landmark. ``records`` are the
    exam's :class:`~explain.delineation_qc.DelineationRecord`, any order."""
    by_key = {(r.lead, r.beat_index): r for r in records}
    out = np.full((len(timeline.beats), len(LANDMARKS)), np.nan)
    for k, beat in enumerate(timeline.beats):
        record = by_key.get((beat.lead, beat.index))
        if record is None:
            continue
        if record.start_sample != int(beat.start):
            raise ValueError("delineation record and timeline disagree on a beat start")
        for j, name in enumerate(LANDMARKS):
            value = getattr(record.fiducials, f"{name}_sample")
            if value is not None:
                out[k, j] = value - record.start_sample
    return out


def template_landmarks(
    timeline: ExamTimeline, peaks_s: np.ndarray, relative_ms: np.ndarray, max_offset_s: float = 0.06
) -> np.ndarray:
    """Beat-local samples ``[S, K]`` of landmarks measured on a median beat, given in
    ms relative to its R peak. Each beat takes the record R peak (``peaks_s``, seconds)
    nearest to its own R peak, NaN when none lies within ``max_offset_s``."""
    out = np.full((len(timeline.beats), len(relative_ms)), np.nan)
    if peaks_s.size == 0:
        return out
    fs = timeline.fs
    for k, beat in enumerate(timeline.beats):
        t = beat.r_peak / fs
        j = int(np.argmin(np.abs(peaks_s - t)))
        if abs(peaks_s[j] - t) <= max_offset_s:
            out[k] = (
                peaks_s[j] + np.asarray(relative_ms, dtype=np.float64) / 1000.0
            ) * fs - beat.start
    return out


def interpolate_nodes(timeline: ExamTimeline, remove: np.ndarray) -> ExamTimeline:
    """Replace the samples under the ``remove`` nodes (exam-local node mask) by the
    straight line between the surviving neighbours, as the build would see them.

    A straight line has no turning points, so the build keeps only the gap rule's
    support nodes on it: each beat keeps its other nodes, gets support nodes where
    a gap now exceeds the rule, and its visibility graph is rebuilt. A beat whose
    nodes would all go keeps its shape.
    """
    beats = list(timeline.beats)
    offset = 0
    for i, beat in enumerate(timeline.beats):
        n = beat.node_pos.size
        drop = remove[offset : offset + n]
        offset += n
        if not drop.any() or drop.all():
            continue
        kept = replace(beat, node_pos=beat.node_pos[~drop], amp=beat.amp[~drop])
        beats[i] = refill_support_nodes(kept, timeline.max_gap_samples)
    return timeline.with_beats(beats)


GRAFT_ANCHORS = {"pr": 1, "qrs": None, "t": 3}


@dataclass(frozen=True)
class GraftDonor:
    """Donor beats per lead for one region: each beat's region nodes relative to the
    anchor, as a deflection from the line between the region's ends, and the region
    duration in samples (the template's, or the median over the beats). A template
    donor has one beat per lead."""

    region: str
    pos: dict[int, list[np.ndarray]]
    amp: dict[int, list[np.ndarray]]
    duration: dict[int, float]


def graft_donor(
    timeline: ExamTimeline, landmarks: np.ndarray, region: str, *, per_beat: bool = False
) -> GraftDonor:
    """Per lead, the interior beats with a delineated ``region``: with ``per_beat`` all
    of them in order, otherwise only the one whose region duration is closest to the
    lead's median (the template). The region is cut from the donor by its two
    landmarks and stored relative to its anchor (QRS onset for PR, R peak for QRS,
    T onset for T), as a deflection from the straight line between its two ends."""
    a, b = REGION_BOUNDS[region]
    pos: dict[int, list[np.ndarray]] = {}
    amp: dict[int, list[np.ndarray]] = {}
    duration: dict[int, float] = {}
    for lead, idx in lead_groups(timeline).items():
        found = {}
        for k in idx:
            beat, m = timeline.beats[k], landmarks[k]
            if interior(beat) and np.isfinite(m[a]) and np.isfinite(m[b]) and m[a] < m[b]:
                found[k] = m[b] - m[a]
        if not found:
            continue
        median = float(np.median(list(found.values())))
        chosen = list(found) if per_beat else [min(found, key=lambda k: abs(found[k] - median))]
        pos[lead], amp[lead] = [], []
        for k in chosen:
            beat, m = timeline.beats[k], landmarks[k]
            lo, hi = m[a], m[b]
            anchor = beat.r_local if GRAFT_ANCHORS[region] is None else m[GRAFT_ANCHORS[region]]
            inside = (beat.node_pos > lo) & (beat.node_pos < hi)
            source = beat.amp.astype(np.float64)
            ends = np.interp([lo, hi], beat.node_pos, source)
            p = np.concatenate([[lo], beat.node_pos[inside], [hi]])
            y = np.concatenate([[ends[0]], source[inside], [ends[1]]])
            pos[lead].append(p - anchor)
            amp[lead].append(y - np.interp(p, [lo, hi], ends))
        duration[lead] = median if per_beat else float(found[chosen[0]])
    return GraftDonor(region, pos, amp, duration)


def graft_region(
    timeline: ExamTimeline,
    landmarks: np.ndarray,
    donor: GraftDonor,
    leads: Sequence[int] | None = None,
) -> EditResult:
    """Replace ``donor.region`` of every beat (of ``leads``; all leads when None) by
    a donor beat of the same lead: the template, or with a per-beat donor the donor's
    beats in turn, so the k-th recipient beat of a lead gets donor beat k (cycling).

    The donor region goes in at the recipient's anchor. The recipient's nodes inside
    the union of its own region and the placed donor region go; the donor's deflection
    is laid on the straight line between the recipient's amplitudes at the ends of
    that union, the gap rule adds support nodes, and the visibility graph is
    rebuilt. A beat without the anchor, without a donor lead, or where the placed
    region would leave less than ``MIN_REST_S`` at either beat end keeps its shape.
    """
    a, b = REGION_BOUNDS[donor.region]
    rest = MIN_REST_S * timeline.fs
    beats = list(timeline.beats)
    asked = kept = 0
    seen: dict[int, int] = {}
    for i, (beat, m) in enumerate(zip(timeline.beats, landmarks, strict=True)):
        if (leads is not None and beat.lead not in leads) or beat.lead not in donor.pos:
            continue
        j = seen.get(beat.lead, 0)
        seen[beat.lead] = j + 1
        j %= len(donor.pos[beat.lead])
        donor_pos, donor_amp = donor.pos[beat.lead][j], donor.amp[beat.lead][j]
        anchor_col = GRAFT_ANCHORS[donor.region]
        anchor = beat.r_local if anchor_col is None else m[anchor_col]
        if not np.isfinite(anchor):
            continue
        asked += 1
        placed = donor_pos + anchor
        lo, hi = placed[0], placed[-1]
        if np.isfinite(m[a]) and np.isfinite(m[b]) and m[a] < m[b]:
            lo, hi = min(lo, m[a]), max(hi, m[b])
        if lo < rest or beat.span - hi < rest:
            kept += 1
            continue
        source = beat.amp.astype(np.float64)
        outside = (beat.node_pos < lo) | (beat.node_pos > hi)
        ends = np.interp([lo, hi], beat.node_pos, source)
        graft = donor_amp + np.interp(placed, [lo, hi], ends)
        keep_graft = (placed > lo) & (placed < hi)
        new_pos = np.concatenate([beat.node_pos[outside], [lo, hi], placed[keep_graft]])
        new_amp = np.concatenate([source[outside], ends, graft[keep_graft]])
        new_pos, first = np.unique(new_pos, return_index=True)
        edited = replace(beat, node_pos=new_pos, amp=new_amp[first].astype(np.float32))
        beats[i] = refill_support_nodes(edited, timeline.max_gap_samples)
    return EditResult(timeline.with_beats(beats), kept / max(1, asked))


@dataclass(frozen=True)
class CrossResult:
    timeline: ExamTimeline
    unchanged_fraction: float
    crossed_fraction: float


def pr_across_beats(timeline: ExamTimeline, landmarks: np.ndarray, target: float) -> CrossResult:
    """Set the PR (P onset to QRS onset) of every beat to ``target`` samples by moving
    its P wave, and the diastole before it, into the time after the previous beat's
    T offset, with the beat cuts kept.

    The lead's nodes are moved as one sequence and then cut again at the stored beat
    boundaries, so a P onset that passes its beat's start lands in the previous beat
    graph, as the build would cut it. Each beat gets end nodes at its first and last
    sample (amplitude interpolated between the moved nodes), the gap rule and a
    rebuilt visibility graph. A beat without P onset, QRS onset, or a contiguous
    previous beat with a T offset, or whose new P onset would come within
    ``MIN_REST_S`` of that T offset, keeps its PR.
    """
    rest = MIN_REST_S * timeline.fs
    out = list(timeline.beats)
    asked = kept = crossed = 0
    for idx in lead_groups(timeline).values():
        pos = np.concatenate([timeline.beats[k].start + timeline.beats[k].node_pos for k in idx])
        amp = np.concatenate([timeline.beats[k].amp.astype(np.float64) for k in idx])
        new = pos.copy()
        changed = False
        for prev, k in pairwise(idx):
            b0, b1 = timeline.beats[prev], timeline.beats[k]
            m0, m1 = landmarks[prev], landmarks[k]
            if b1.index != b0.index + 1 or b0.end + 1 != b1.start:
                continue
            if not (np.isfinite(m1[0]) and np.isfinite(m1[1]) and np.isfinite(m0[4])):
                continue
            asked += 1
            t_off, p_on, qrs_on = b0.start + m0[4], b1.start + m1[0], b1.start + m1[1]
            new_p = qrs_on - target
            if not (t_off < p_on < qrs_on) or new_p - t_off < rest:
                kept += 1
                continue
            crossed += new_p < b1.start
            inside = (pos > t_off) & (pos < qrs_on)
            new[inside] = np.interp(pos[inside], [t_off, p_on, qrs_on], [t_off, new_p, qrs_on])
            changed |= new_p != p_on
        if not changed:
            continue
        for k in idx:
            beat = timeline.beats[k]
            sel = (new > beat.start) & (new < beat.end)
            ends = np.interp([beat.start, beat.end], new, amp)
            local = np.concatenate([[0.0], new[sel] - beat.start, [beat.span]])
            values = np.concatenate([[ends[0]], amp[sel], [ends[1]]]).astype(np.float32)
            moved = replace(beat, node_pos=local, amp=values)
            out[k] = refill_support_nodes(moved, timeline.max_gap_samples)
    return CrossResult(
        timeline.with_beats(out), kept / max(1, asked), crossed / max(1, asked - kept)
    )
