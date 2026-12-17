from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from itertools import pairwise

import numpy as np
import pytest
import torch

from dataset.beats import BoundaryType
from explain.clinical_alignment import FIXED_PR_WINDOW, FIXED_QRS_WINDOW, FIXED_T_WINDOW
from explain.timeline import (
    Beat,
    EditResult,
    ExamTimeline,
    equalize_rr,
    interval_preserving_rate,
    measured_heart_rate_bpm,
    measured_rr_cv,
    rebuild_dual_nvg,
    scale_segment,
    scale_segment_fixed_hr,
    shuffled_beats,
    template_beats,
    to_data,
    uniform_rate,
)
from training.beat_timing import BEAT_FEATURE_NAMES

pytestmark = pytest.mark.unit

FS = 500.0
FEATURE = {name: i for i, name in enumerate(BEAT_FEATURE_NAMES)}
LANDMARK_OFFSETS_S = np.array([-0.20, -0.04, 0.05, 0.15, 0.30])
WINDOWS = {"pr": FIXED_PR_WINDOW, "qrs": FIXED_QRS_WINDOW, "t": FIXED_T_WINDOW}
SEGMENT_COLS = {"pr": (0, 1), "qrs": (1, 2), "t": (3, 4)}


def _r_peaks(rr_s: Sequence[float], first_r: float = 300.0) -> np.ndarray:
    return first_r + np.concatenate([[0.0], np.cumsum(np.asarray(rr_s) * FS)])


def make_timeline(
    rr_s: Sequence[float] = (1.0, 1.2, 1.1, 1.3, 1.05, 1.15, 1.25),
    *,
    n_leads: int = 2,
    seed: int = 0,
) -> ExamTimeline:
    """A gapless global-beat exam like ``global_beat_spans``: beat ends one sample before
    the next start, with nodes on every landmark and fixed-window bound."""
    rng = np.random.default_rng(seed)
    r = _r_peaks(rr_s)
    n_beats = r.size
    splits = r[:-1] + np.rint(0.5 * np.diff(r))
    starts = np.concatenate([[0.0], splits])
    ends = np.concatenate([splits - 1.0, [r[-1] + 0.6 * FS]])
    boundary = [BoundaryType.FIRST, *[BoundaryType.MIDDLE] * (n_beats - 2), BoundaryType.LAST]
    beats = []
    for lead in range(n_leads):
        for b in range(n_beats):
            span, r_local = ends[b] - starts[b], r[b] - starts[b]
            marks = r_local + LANDMARK_OFFSETS_S * FS
            bounds = [r_local + FS * v for w in WINDOWS.values() for v in (w.lo, w.hi)]
            pos = np.concatenate(
                [[0.0, span, r_local], marks, bounds, np.rint(rng.uniform(0, span, 30))]
            )
            pos = np.unique(pos[(pos >= 0) & (pos <= span)])
            amp = rng.standard_normal(pos.size).astype(np.float32)
            beats.append(
                Beat(
                    lead=lead,
                    index=b,
                    start=float(starts[b]),
                    end=float(ends[b]),
                    r_peak=float(r[b]),
                    boundary=int(boundary[b]),
                    polarity=1,
                    node_pos=pos,
                    amp=amp,
                    edge_index=rebuild_dual_nvg(pos, amp.astype(np.float64)),
                )
            )
    return ExamTimeline(
        beats=tuple(beats),
        fs=FS,
        node_features=("amplitude", "t_norm_beat", "dt_consecutive"),
        edge_attr_names=("delta_t", "delta_y"),
        labels=np.zeros(5, dtype=np.uint8),
    )


def landmarks_for(timeline: ExamTimeline) -> np.ndarray:
    return np.stack([b.r_local + LANDMARK_OFFSETS_S * FS for b in timeline.beats])


def node_at(beat: Beat, local: float) -> int:
    k = int(np.argmin(np.abs(beat.node_pos - local)))
    assert abs(beat.node_pos[k] - local) < 1e-9
    return k


def lead_beats(timeline: ExamTimeline, lead: int) -> list[Beat]:
    return [b for b in timeline.beats if b.lead == lead]


def assert_valid_layout(timeline: ExamTimeline) -> None:
    for lead in {b.lead for b in timeline.beats}:
        beats = lead_beats(timeline, lead)
        for a, b in pairwise(beats):
            assert a.end < b.start, (a.index, a.end, b.start)
        for b in beats:
            assert b.start <= b.r_peak <= b.end
            assert b.node_pos[0] >= -1e-9 and b.node_pos[-1] <= b.span + 1e-9
            assert np.all(np.diff(b.node_pos) > 0)
            np.testing.assert_array_equal(
                b.edge_index, rebuild_dual_nvg(b.node_pos, b.amp.astype(np.float64))
            )


def test_measured_heart_rate_and_rr_cv() -> None:
    rr = np.array([1.0, 1.2, 1.1, 1.3, 1.05, 1.15, 1.25])
    timeline = make_timeline(rr)
    assert measured_heart_rate_bpm(timeline) == pytest.approx(60.0 / np.median(rr), rel=1e-12)
    assert measured_rr_cv(timeline) == pytest.approx(np.std(rr) / np.mean(rr), rel=1e-12)
    single = timeline.with_beats(timeline.beats[:1])
    assert np.isnan(measured_heart_rate_bpm(single)) and np.isnan(measured_rr_cv(single))


def test_edit_result_feasibility_threshold() -> None:
    timeline = make_timeline()
    assert EditResult(timeline, 0.10, n_asked=10, n_unchanged=1).feasible
    assert not EditResult(timeline, 0.11, n_asked=10, n_unchanged=2).feasible
    assert not EditResult(timeline, 0.0, n_asked=0, n_unchanged=0).feasible


def test_equalize_rr_puts_beats_on_a_non_overlapping_median_grid() -> None:
    timeline = make_timeline()
    hr = measured_heart_rate_bpm(timeline)
    eq = equalize_rr(timeline)
    assert measured_rr_cv(timeline) > 0.05
    assert measured_rr_cv(eq) < 1e-12
    assert measured_heart_rate_bpm(eq) == pytest.approx(hr, rel=1e-12)
    assert_valid_layout(eq)
    for before, after in zip(timeline.beats, eq.beats, strict=True):
        np.testing.assert_array_equal(after.amp, before.amp)
    for lead in (0, 1):
        old, new = lead_beats(timeline, lead), lead_beats(eq, lead)
        assert new[0].start == old[0].start and new[0].r_peak == old[0].r_peak
        gaps_old = [b.start - a.end for a, b in pairwise(old)]
        gaps_new = [b.start - a.end for a, b in pairwise(new)]
        np.testing.assert_allclose(gaps_new, gaps_old, atol=1e-9)

    feat = to_data(eq).beat_feat.numpy()
    med_rr = 60.0 / hr
    interior = [k for k, b in enumerate(eq.beats) if b.boundary == BoundaryType.MIDDLE]
    np.testing.assert_allclose(feat[interior, FEATURE["rr_prev"]], med_rr, rtol=1e-6)
    np.testing.assert_allclose(feat[interior, FEATURE["rr_next"]], med_rr, rtol=1e-6)
    np.testing.assert_allclose(feat[:, FEATURE["hr_local"]], 60.0 / med_rr / 100.0, rtol=1e-6)
    spans = np.array([(b.end - b.start + 1.0) / FS for b in eq.beats])
    np.testing.assert_allclose(feat[:, FEATURE["beat_span"]], spans, rtol=1e-6)
    np.testing.assert_allclose(feat[interior, FEATURE["beat_span"]], med_rr, rtol=1e-6)


def test_uniform_rate_hits_target_bpm_and_keeps_amplitudes() -> None:
    timeline = make_timeline()
    fast = uniform_rate(timeline, 90.0)
    assert measured_heart_rate_bpm(fast) == pytest.approx(90.0, rel=1e-9)
    assert_valid_layout(fast)
    torch.testing.assert_close(to_data(fast).x[:, 0], to_data(timeline).x[:, 0])
    for lead in (0, 1):
        assert lead_beats(fast, lead)[0].start == lead_beats(timeline, lead)[0].start
    with pytest.raises(ValueError):
        uniform_rate(timeline, 0.0)


def _identity(beat: Beat) -> bytes:
    return beat.amp.tobytes()


def test_shuffled_beats_permutes_interior_beats_with_one_permutation_per_exam() -> None:
    timeline = make_timeline()
    out = shuffled_beats(timeline, np.random.default_rng(3))
    assert_valid_layout(out)
    orders = []
    for lead in (0, 1):
        old, new = lead_beats(timeline, lead), lead_beats(out, lead)
        assert _identity(new[0]) == _identity(old[0])
        assert _identity(new[-1]) == _identity(old[-1])
        assert [b.boundary for b in new] == [b.boundary for b in old]
        source = {_identity(b): b.index for b in old}
        order = [source[_identity(b)] for b in new]
        assert sorted(order) == list(range(len(old)))
        orders.append(order)
    assert orders[0] == orders[1]
    assert orders[0] != list(range(len(orders[0])))
    rr_new = np.diff([b.r_peak for b in lead_beats(out, 0)])
    rr_old = np.diff([b.r_peak for b in lead_beats(timeline, 0)])
    assert not np.allclose(rr_new, rr_old)


def test_template_beats_without_rr_equalizes_interior_beats() -> None:
    timeline = make_timeline()
    out = template_beats(timeline, keep_rr=False)
    assert_valid_layout(out)
    for lead in (0, 1):
        old, new = lead_beats(timeline, lead), lead_beats(out, lead)
        inner_old = [b for b in old if b.boundary == BoundaryType.MIDDLE]
        med = np.median([b.span for b in inner_old])
        tpl = min(inner_old, key=lambda b: (abs(b.span - med), b.index))
        inner_new = new[1:-1]
        assert all(b.span == tpl.span for b in inner_new)
        assert all(_identity(b) == _identity(tpl) for b in inner_new)
        assert _identity(new[0]) == _identity(old[0]) and _identity(new[-1]) == _identity(old[-1])
        rr = np.diff([b.r_peak for b in inner_new])
        np.testing.assert_allclose(rr, rr[0], atol=1e-9)


def test_template_beats_with_rr_keeps_the_r_peak_sequence() -> None:
    timeline = make_timeline()
    out = template_beats(timeline, keep_rr=True)
    assert_valid_layout(out)
    for before, after in zip(timeline.beats, out.beats, strict=True):
        assert after.start == pytest.approx(before.start, abs=1e-9)
        assert after.end == pytest.approx(before.end, abs=1e-9)
        assert after.r_peak == pytest.approx(before.r_peak, abs=1e-9)
    for lead in (0, 1):
        inner = lead_beats(out, lead)[1:-1]
        assert len({_identity(b) for b in inner}) == 1
    torch.testing.assert_close(
        to_data(out).beat_feat[:, : FEATURE["log_rr_ratio"] + 1],
        to_data(timeline).beat_feat[:, : FEATURE["log_rr_ratio"] + 1],
    )


def test_interval_preserving_rate_keeps_p_to_t_and_reaches_target() -> None:
    timeline = make_timeline()
    marks = landmarks_for(timeline)
    target = 75.0
    result = interval_preserving_rate(timeline, marks, target)
    out = result.timeline
    assert result.n_asked == 12 and result.n_unchanged == 0 and result.feasible
    assert_valid_layout(out)
    for k, (before, after) in enumerate(zip(timeline.beats, out.beats, strict=True)):
        p_on, t_off = marks[k, 0], marks[k, 4]
        i_p, i_t = node_at(before, p_on), node_at(before, t_off)
        duration_old = (before.node_pos[i_t] - before.node_pos[i_p]) / FS
        duration_new = (after.node_pos[i_t] - after.node_pos[i_p]) / FS
        assert abs(duration_new - duration_old) < 1e-4
        if before.boundary == BoundaryType.MIDDLE:
            nxt = out.beats[k + 1]
            assert (nxt.start - after.start) / FS == pytest.approx(60.0 / target, rel=1e-12)
    feat = to_data(out).beat_feat.numpy()
    interior = [k for k, b in enumerate(out.beats) if b.boundary == BoundaryType.MIDDLE]
    np.testing.assert_allclose(feat[interior, FEATURE["beat_span"]], 60.0 / target, rtol=1e-6)
    assert measured_heart_rate_bpm(out) == pytest.approx(target, rel=1e-6)
    assert result.achieved_bpm == pytest.approx(target, rel=1e-6)
    assert result.achieved_rr_cv is not None and result.achieved_rr_cv < 1e-9
    assert measured_heart_rate_bpm(timeline) < 0.75 * target


def test_interval_preserving_rate_keeps_leads_synced_and_rejects_missed_target_bpm() -> None:
    short = make_timeline(rr_s=(0.8, 0.8), n_leads=2)
    marks = landmarks_for(short)
    marks[0, 4] = np.nan
    result = interval_preserving_rate(short, marks, 100.0)
    out = result.timeline
    assert_valid_layout(out)
    r0 = [b.r_peak for b in lead_beats(out, 0)]
    r1 = [b.r_peak for b in lead_beats(out, 1)]
    np.testing.assert_allclose(r0, r1, atol=1e-9)
    assert not result.feasible
    assert result.achieved_bpm is not None and abs(result.achieved_bpm - 100.0) > 5.0


def test_interval_preserving_rate_handles_short_exams_and_keeps_leads_synced() -> None:
    three = make_timeline((1.0, 1.0))
    res3 = interval_preserving_rate(three, landmarks_for(three), 100.0)
    assert res3.feasible and res3.achieved_bpm == pytest.approx(100.0, rel=1e-6)

    two = make_timeline((1.0,))
    res2 = interval_preserving_rate(two, landmarks_for(two), 100.0)
    assert res2.n_asked == 0 and res2.unchanged_fraction == 1.0 and not res2.feasible

    tl = make_timeline((1.0, 1.1, 1.05, 1.15))
    marks = landmarks_for(tl)
    marks[1, 0] -= 15.0
    synced = interval_preserving_rate(tl, marks, 80.0).timeline
    r0 = np.array([b.r_peak for b in lead_beats(synced, 0)])
    r1 = np.array([b.r_peak for b in lead_beats(synced, 1)])
    np.testing.assert_allclose(r0, r1, atol=1e-9)


def test_interval_preserving_rate_tracks_infeasible_and_missing_beats() -> None:
    timeline = make_timeline()
    marks = landmarks_for(timeline)
    fast = interval_preserving_rate(timeline, marks, 220.0)
    assert fast.n_asked == 12 and fast.n_unchanged == 12
    assert fast.unchanged_fraction == 1.0 and not fast.feasible
    for before, after in zip(timeline.beats, fast.timeline.beats, strict=True):
        np.testing.assert_array_equal(after.node_pos, before.node_pos)

    marks[2, 0] = np.nan
    marks[3, [1, 2]] = marks[3, [2, 1]]
    partial = interval_preserving_rate(timeline, marks, 70.0)
    assert partial.n_unchanged == 4
    assert partial.unchanged_fraction == pytest.approx(4 / 12)
    np.testing.assert_array_equal(partial.timeline.beats[2].node_pos, timeline.beats[2].node_pos)
    np.testing.assert_allclose(
        [b.r_peak for b in lead_beats(partial.timeline, 0)],
        [b.r_peak for b in lead_beats(partial.timeline, 1)],
        atol=1e-9,
    )

    with pytest.raises(ValueError):
        interval_preserving_rate(timeline, marks[:-1], 70.0)


def _segment_bounds(beat: Beat, segment: str, marks: np.ndarray | None) -> tuple[float, float]:
    if marks is None:
        w = WINDOWS[segment]
        return beat.r_local + w.lo * FS, beat.r_local + w.hi * FS
    a, b = SEGMENT_COLS[segment]
    return float(marks[a]), float(marks[b])


@pytest.mark.parametrize("use_landmarks", [True, False])
@pytest.mark.parametrize("factor", [1.3, 0.7])
@pytest.mark.parametrize("segment", ["pr", "qrs", "t"])
def test_scale_segment_fixed_hr_scales_segment_and_keeps_timing(
    segment: str, factor: float, use_landmarks: bool
) -> None:
    timeline = make_timeline((1.2, 1.4, 1.3, 1.5, 1.25, 1.35, 1.45))
    marks = landmarks_for(timeline) if use_landmarks else None
    result = scale_segment_fixed_hr(timeline, segment, factor, landmarks=marks)
    out = result.timeline
    interior_count = sum(b.boundary == BoundaryType.MIDDLE for b in timeline.beats)
    assert result.n_asked == interior_count
    assert result.n_unchanged == 0 and result.feasible

    intact, edited = to_data(timeline), to_data(out)
    assert torch.equal(edited.beat_rpeak_t, intact.beat_rpeak_t)
    assert torch.equal(edited.beat_feat, intact.beat_feat)
    assert measured_heart_rate_bpm(out) == measured_heart_rate_bpm(timeline)
    assert measured_rr_cv(out) == measured_rr_cv(timeline)
    torch.testing.assert_close(edited.x[:, 0], intact.x[:, 0])
    assert bool((edited.edge_index[0] < edited.edge_index[1]).all())
    assert not torch.equal(edited.node_rpeak_t, intact.node_rpeak_t)

    for k, (before, after) in enumerate(zip(timeline.beats, out.beats, strict=True)):
        assert (after.start, after.end, after.r_peak) == (before.start, before.end, before.r_peak)
        if before.boundary != BoundaryType.MIDDLE:
            assert after is before
            continue
        np.testing.assert_array_equal(
            after.edge_index, rebuild_dual_nvg(after.node_pos, after.amp.astype(np.float64))
        )
        lo, hi = _segment_bounds(before, segment, None if marks is None else marks[k])
        i_lo, i_hi = node_at(before, lo), node_at(before, hi)
        new_len = after.node_pos[i_hi] - after.node_pos[i_lo]
        assert new_len == pytest.approx(factor * (hi - lo), rel=1e-9)
        i_r = node_at(before, before.r_local)
        assert after.node_pos[i_r] == pytest.approx(before.r_local, abs=1e-9)
        assert after.node_pos[-1] == pytest.approx(before.span, abs=1e-9)
        if segment == "pr":
            tail = before.node_pos >= hi
            np.testing.assert_allclose(after.node_pos[tail], before.node_pos[tail], atol=1e-9)
        if segment == "t":
            head = before.node_pos <= lo
            np.testing.assert_allclose(after.node_pos[head], before.node_pos[head], atol=1e-9)


def test_scale_segment_fixed_hr_qrs_moves_p_and_t_rigidly_with_landmarks() -> None:
    timeline = make_timeline()
    marks = landmarks_for(timeline)
    out = scale_segment_fixed_hr(timeline, "qrs", 1.5, landmarks=marks).timeline
    for k, (before, after) in enumerate(zip(timeline.beats, out.beats, strict=True)):
        if before.boundary != BoundaryType.MIDDLE:
            assert after is before
            continue
        p_on, qrs_on, qrs_off, t_on, t_off = marks[k]
        p_block = (before.node_pos >= p_on) & (before.node_pos <= qrs_on)
        t_block = (before.node_pos >= qrs_off) & (before.node_pos <= t_off)
        shift_p = after.node_pos[p_block] - before.node_pos[p_block]
        shift_t = after.node_pos[t_block] - before.node_pos[t_block]
        np.testing.assert_allclose(shift_p, -(before.r_local - qrs_on) * 0.5, atol=1e-9)
        np.testing.assert_allclose(shift_t, (qrs_off - before.r_local) * 0.5, atol=1e-9)
        i_t_on = node_at(before, t_on)
        assert after.node_pos[node_at(before, t_off)] - after.node_pos[i_t_on] == pytest.approx(
            t_off - t_on, abs=1e-9
        )

    marks_edge = landmarks_for(timeline)
    marks_edge[1, 0] = 0.0
    res_edge = scale_segment_fixed_hr(timeline, "qrs", 1.5, landmarks=marks_edge)
    assert res_edge.n_unchanged == 1 and res_edge.timeline.beats[1] is timeline.beats[1]


def test_scale_segment_fixed_hr_tracks_infeasible_and_invalid_beats() -> None:
    timeline = make_timeline()
    marks = landmarks_for(timeline)
    interior_count = sum(b.boundary == BoundaryType.MIDDLE for b in timeline.beats)
    big = scale_segment_fixed_hr(timeline, "t", 5.0, landmarks=marks)
    assert big.n_unchanged == big.n_asked == interior_count and not big.feasible
    for before, after in zip(timeline.beats, big.timeline.beats, strict=True):
        assert after is before

    marks[1, 3] = np.nan
    marks[2, 3], marks[2, 4] = marks[2, 4], marks[2, 3]
    partial = scale_segment_fixed_hr(timeline, "t", 1.2, landmarks=marks)
    assert partial.n_unchanged == 2 and partial.unchanged_fraction == pytest.approx(
        2 / interior_count
    )
    assert partial.feasible is False

    same = scale_segment_fixed_hr(timeline, "pr", 1.0)
    assert same.n_unchanged == 0
    assert all(a is b for a, b in zip(same.timeline.beats, timeline.beats, strict=True))

    with pytest.raises(ValueError):
        scale_segment_fixed_hr(timeline, "st", 1.2)  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError):
        scale_segment_fixed_hr(timeline, "qrs", 0.0)


def test_scale_segment_fixed_hr_respects_min_rest() -> None:
    timeline = make_timeline()
    marks = landmarks_for(timeline)
    beat = timeline.beats[4]
    marks[4, 0] = 15.0
    marks[4, 1] = 15.0 + 32.0
    assert marks[4, 1] < beat.r_local
    ok = scale_segment_fixed_hr(timeline, "pr", 1.1, landmarks=marks)
    blocked = scale_segment_fixed_hr(timeline, "pr", 1.5, landmarks=marks)
    assert ok.n_unchanged == 0
    assert blocked.n_unchanged == 1 and blocked.timeline.beats[4] is beat


def test_scale_segment_changes_span_but_fixed_hr_variant_does_not() -> None:
    timeline = make_timeline()
    legacy = scale_segment(timeline, FIXED_PR_WINDOW.lo, FIXED_PR_WINDOW.hi, 1.5)
    assert legacy.beats[1].span != timeline.beats[1].span
    fixed = scale_segment_fixed_hr(timeline, "pr", 1.5).timeline
    assert [b.span for b in fixed.beats] == [b.span for b in timeline.beats]


def test_edits_leave_timeline_loadable() -> None:
    timeline = make_timeline()
    marks = landmarks_for(timeline)
    edits = [
        equalize_rr(timeline),
        uniform_rate(timeline, 120.0),
        shuffled_beats(timeline, np.random.default_rng(0)),
        template_beats(timeline),
        template_beats(timeline, keep_rr=True),
        interval_preserving_rate(timeline, marks, 90.0).timeline,
        scale_segment_fixed_hr(timeline, "qrs", 1.4).timeline,
    ]
    for edited in edits:
        assert_valid_layout(edited)
        data = to_data(edited)
        assert bool(torch.isfinite(data.x).all()) and bool(torch.isfinite(data.beat_feat).all())
        assert bool((data.edge_attr[:, 0] > 0).all())


def test_unedited_beats_keep_exact_integer_coordinates() -> None:
    timeline = make_timeline()
    tagged = timeline.with_beats(
        [
            replace(
                b,
                node_t_u16=b.node_pos.astype(np.uint16),
                node_y_i16=np.zeros(b.node_pos.size, dtype=np.int16),
            )
            for b in timeline.beats
        ]
    )
    out = scale_segment_fixed_hr(tagged, "t", 1.0).timeline
    assert all(b.node_t_u16 is not None for b in out.beats)
