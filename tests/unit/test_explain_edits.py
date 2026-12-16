from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
import torch

from dataset.beats import BoundaryType
from dataset.graph_ops import build_visibility_graph
from explain import beat_edits as edits
from explain.chords import CHORD_SETS, REGIONS, chord_sets, node_regions
from explain.controls import ReadoutDrop
from explain.timeline import Beat, ExamTimeline
from models.axial import REGION_WINDOWS_S, RegionalReadout

pytestmark = pytest.mark.unit

FS = 300.0
SPANS = (240, 260, 300, 220, 280, 250, 240)
P_ON, QRS_ON, QRS_OFF, T_ON, T_OFF = -45, -12, 18, 30, 95


def beat_landmarks_of(span: int) -> np.ndarray:
    r = span // 2
    return np.array([r + P_ON, r + QRS_ON, r + QRS_OFF, r + T_ON, r + T_OFF], dtype=float)


def make_beat(lead: int, index: int, start: float, span: int, boundary: int) -> Beat:
    r = span // 2
    grid = np.arange(0, span + 1, 7, dtype=float)
    pos = np.unique(np.concatenate([grid, [span], beat_landmarks_of(span)]))
    t = (pos - r) / FS
    amp = (
        0.15 * np.exp(-(((t + 0.11) / 0.03) ** 2))
        + np.exp(-((t / 0.012) ** 2))
        - 0.2 * np.exp(-(((t - 0.025) / 0.01) ** 2))
        + 0.3 * np.exp(-(((t - 0.23) / 0.05) ** 2))
        + 0.01 * np.sin(index + 7 * t)
    ).astype(np.float32)
    return Beat(
        lead=lead,
        index=index,
        start=float(start),
        end=float(start + span),
        r_peak=float(start + r),
        boundary=boundary,
        polarity=1,
        node_pos=pos,
        amp=amp,
        edge_index=build_visibility_graph(amp.astype(np.float64)),
    )


def make_timeline(spans=SPANS, leads=(0,)) -> tuple[ExamTimeline, np.ndarray]:
    beats, marks = [], []
    for lead in leads:
        start = 0.0
        for k, span in enumerate(spans):
            boundary = (
                BoundaryType.FIRST
                if k == 0
                else BoundaryType.LAST
                if k == len(spans) - 1
                else BoundaryType.MIDDLE
            )
            beats.append(make_beat(lead, k, start, span, boundary))
            marks.append(beat_landmarks_of(span))
            start += span + 1
    timeline = ExamTimeline(
        beats=tuple(beats),
        fs=FS,
        max_gap_samples=24,
        node_features=("amplitude", "t_norm_beat"),
        edge_attr_names=("delta_t", "delta_y"),
        labels=np.zeros(6, dtype=np.uint8),
    )
    return timeline, np.array(marks)


def position_of(beat: Beat, original: Beat, landmark: float) -> float:
    """Where the node that sat at ``landmark`` in ``original`` is now (fixed topology)."""
    return float(beat.node_pos[int(np.flatnonzero(original.node_pos == landmark)[0])])


def interior_spans(timeline: ExamTimeline) -> np.ndarray:
    return np.array([b.span for b in timeline.beats if b.boundary == BoundaryType.MIDDLE])


@pytest.mark.parametrize(
    ("region", "target"), [("pr", 60.0), ("pr", 20.0), ("qrs", 45.0), ("qrs", 18.0)]
)
def test_segment_duration_reaches_the_target_and_keeps_the_rest(region: str, target: float) -> None:
    timeline, marks = make_timeline()
    a, b = edits.REGION_BOUNDS[region]
    result = edits.segment_duration(timeline, marks, region, target, rebuild=False)
    assert result.unchanged_fraction == 0.0
    for beat, original, m in zip(result.timeline.beats, timeline.beats, marks, strict=True):
        lo, hi = position_of(beat, original, m[a]), position_of(beat, original, m[b])
        assert hi - lo == pytest.approx(target)
        assert (beat.start, beat.end, beat.r_peak) == (
            original.start,
            original.end,
            original.r_peak,
        )
        np.testing.assert_array_equal(beat.amp, original.amp)
        np.testing.assert_array_equal(beat.edge_index, original.edge_index)
    rebuilt = edits.segment_duration(timeline, marks, region, target, rebuild=True)
    for fixed, rebuilt_beat in zip(result.timeline.beats, rebuilt.timeline.beats, strict=True):
        assert np.isin(fixed.node_pos, rebuilt_beat.node_pos).all()
        assert float(np.diff(rebuilt_beat.node_pos).max()) <= timeline.max_gap_samples + 1


def test_template_with_rr_keeps_every_span_and_without_rr_takes_the_template_span() -> None:
    timeline, _ = make_timeline()
    kept = edits.template(timeline, keep_rr=True)
    np.testing.assert_allclose(interior_spans(kept), interior_spans(timeline))
    plain = edits.template(timeline, keep_rr=False)
    spans = interior_spans(plain)
    np.testing.assert_allclose(spans, spans[0])
    tpl = timeline.beats[edits.template_index(timeline, list(range(len(SPANS))))]
    for beat in plain.beats:
        if beat.boundary == BoundaryType.MIDDLE:
            np.testing.assert_array_equal(beat.amp, tpl.amp)
            assert beat.span == tpl.span
    assert not np.allclose(interior_spans(timeline), interior_spans(timeline)[0])


def test_rr_regularized_sets_every_interior_span_to_the_lead_median() -> None:
    timeline, _ = make_timeline()
    out = edits.rr_regularized(timeline)
    median = float(np.median(interior_spans(timeline)))
    np.testing.assert_allclose(interior_spans(out), median)
    assert not np.allclose(interior_spans(timeline), median)
    for b0, b1 in zip(timeline.beats, out.beats, strict=True):
        if b0.boundary != BoundaryType.MIDDLE:
            assert b1.span == b0.span


def test_rr_irregularized_draws_each_span_ratio_from_the_donor_ratios() -> None:
    timeline, _ = make_timeline(leads=(0, 1))
    ratios = np.array([0.8, 1.25])
    out = edits.rr_irregularized(timeline, ratios, np.random.default_rng(3))
    median = float(np.median(interior_spans(timeline)))
    got = interior_spans(out) / median
    assert np.all(np.isclose(got[:, None], ratios[None, :]).any(axis=1))
    per_lead = got.reshape(2, -1)
    np.testing.assert_allclose(per_lead[0], per_lead[1])
    assert len(np.unique(np.round(got, 6))) == 2


def test_shuffled_permutes_the_interior_beats_and_keeps_the_ends() -> None:
    timeline, _ = make_timeline()
    out = edits.shuffled(timeline, np.random.default_rng(1))
    before = [tuple(b.amp) for b in timeline.beats]
    after = [tuple(b.amp) for b in out.beats]
    assert after[0] == before[0] and after[-1] == before[-1]
    assert sorted(after[1:-1]) == sorted(before[1:-1])
    assert after[1:-1] != before[1:-1]
    for b0, b1 in zip(timeline.beats, out.beats, strict=True):
        assert (b1.lead, b1.index, b1.boundary) == (b0.lead, b0.index, b0.boundary)
    starts = [b.start for b in out.beats]
    ends = [b.end for b in out.beats]
    np.testing.assert_allclose(np.array(starts[1:]), np.array(ends[:-1]) + 1)


def test_interval_preserving_rate_keeps_pr_qrs_qt_and_scales_the_span() -> None:
    timeline, marks = make_timeline()
    factor = 1.3
    result = edits.interval_preserving_rate(timeline, marks, factor, rebuild=False)
    assert result.unchanged_fraction == 0.0
    for beat, original, m in zip(result.timeline.beats, timeline.beats, marks, strict=True):
        where = {j: position_of(beat, original, m[j]) for j in range(5)}
        assert where[1] - where[0] == pytest.approx(m[1] - m[0])
        assert where[2] - where[1] == pytest.approx(m[2] - m[1])
        assert where[4] - where[1] == pytest.approx(m[4] - m[1])
        assert beat.span == pytest.approx(original.span * factor)
        assert beat.r_local - where[1] == pytest.approx(original.r_local - m[1])


@pytest.mark.parametrize("factor", [0.0, 0.5, -1.0])
def test_segment_amplitude_scales_the_deflection_from_the_region_chord(factor: float) -> None:
    timeline, marks = make_timeline()
    out = edits.segment_amplitude(timeline, marks, "qrs", factor).timeline
    for beat, original, m in zip(out.beats, timeline.beats, marks, strict=True):
        lo, hi = m[1], m[2]
        inside = (original.node_pos >= lo) & (original.node_pos <= hi)
        amp = original.amp.astype(np.float64)
        ends = np.interp([lo, hi], original.node_pos, amp)
        line = np.interp(original.node_pos, [lo, hi], ends)
        np.testing.assert_allclose(
            beat.amp[inside], (line + factor * (amp - line))[inside], atol=1e-6
        )
        np.testing.assert_array_equal(beat.amp[~inside], original.amp[~inside])
        np.testing.assert_array_equal(
            beat.edge_index, build_visibility_graph(beat.amp.astype(np.float64))
        )


def test_uniform_rate_with_the_gap_rule_adds_support_nodes_only_when_asked() -> None:
    timeline, _ = make_timeline()
    plain = edits.uniform_rate(timeline, 4.0)
    rule = edits.uniform_rate(timeline, 4.0, rebuild=True)
    for b0, b1, b2 in zip(timeline.beats, plain.beats, rule.beats, strict=True):
        assert b1.node_pos.size == b0.node_pos.size
        assert b2.span == pytest.approx(4.0 * b0.span)
        assert float(np.diff(b2.node_pos).max()) <= timeline.max_gap_samples + 1
        assert b2.node_pos.size > b1.node_pos.size


def test_readout_drop_removes_flagged_nodes_from_the_window_means_only() -> None:
    torch.manual_seed(0)
    hidden = 4
    readout = RegionalReadout(hidden)
    captured: list[torch.Tensor] = []
    readout.proj.register_forward_pre_hook(lambda _m, args: captured.append(args[0]))
    hook = ReadoutDrop()
    readout.register_forward_pre_hook(hook)
    rpeak_t = torch.tensor([-0.30, -0.20, -0.10, -0.02, 0.05, 0.20, 0.30])
    h = torch.randn(rpeak_t.numel(), hidden)
    batch = torch.zeros(rpeak_t.numel(), dtype=torch.long)
    drop = torch.tensor([True, False, False, True, False, False, False])
    readout(h, rpeak_t, batch, 1)
    hook.drop = drop
    readout(h, rpeak_t, batch, 1)
    full, dropped = captured[0][0].view(5, hidden), captured[1][0].view(5, hidden)
    for w, (lo, hi) in enumerate(REGION_WINDOWS_S):
        inside = (rpeak_t >= lo) & (rpeak_t < hi)
        torch.testing.assert_close(full[w], h[inside].mean(0))
        kept = inside & ~drop
        torch.testing.assert_close(dropped[w], h[kept].mean(0))
    torch.testing.assert_close(dropped[3:], full[3:])


def test_chord_sets_join_their_regions_and_random_sets_match_in_count() -> None:
    timeline, marks = make_timeline()
    codes = node_regions(timeline, marks)
    sets, random, every = chord_sets(timeline, codes, np.random.default_rng(0))
    src = np.concatenate([b.edge_index[0] for b in timeline.beats])
    dst = np.concatenate([b.edge_index[1] for b in timeline.beats])
    code = np.concatenate([c for c in codes])
    offsets = np.cumsum([0] + [b.node_pos.size for b in timeline.beats])[:-1]
    shift = np.concatenate(
        [np.full(b.edge_index.shape[1], o) for b, o in zip(timeline.beats, offsets, strict=True)]
    )
    gsrc, gdst = src + shift, dst + shift
    np.testing.assert_array_equal(every, np.flatnonzero(dst - src > 1))
    for name, (a, b) in CHORD_SETS.items():
        target = sets[name]
        assert target.size > 0
        assert np.all(dst[target] - src[target] > 1)
        assert np.all(code[gsrc[target]] == REGIONS.index(a))
        assert np.all(code[gdst[target]] == REGIONS.index(b))
        assert random[name].size == target.size
        assert np.intersect1d(random[name], target).size == 0
        assert np.all(dst[random[name]] - src[random[name]] > 1)


@pytest.mark.parametrize("target", [30.0, 60.0, 80.0])
def test_p_shift_reaches_the_pr_and_moves_the_p_wave_as_a_block(target: float) -> None:
    timeline, marks = make_timeline()
    p_off = marks[:, 0] + 15.0
    result = edits.p_shift(timeline, marks, p_off, target, rebuild=False)
    assert result.unchanged_fraction == 0.0
    for beat, original, m, off in zip(
        result.timeline.beats, timeline.beats, marks, p_off, strict=True
    ):
        on = position_of(beat, original, m[0])
        assert position_of(beat, original, m[1]) - on == pytest.approx(target)
        inside = (original.node_pos >= m[0]) & (original.node_pos <= off)
        moved = beat.node_pos[inside] - original.node_pos[inside]
        np.testing.assert_allclose(moved, moved[0])
        after = original.node_pos >= m[1]
        np.testing.assert_array_equal(beat.node_pos[after], original.node_pos[after])
        assert (beat.start, beat.end, beat.r_peak) == (
            original.start,
            original.end,
            original.r_peak,
        )
        np.testing.assert_array_equal(beat.amp, original.amp)


def test_p_shift_keeps_a_beat_whose_pr_segment_would_vanish() -> None:
    timeline, marks = make_timeline()
    p_off = marks[:, 0] + 20.0
    result = edits.p_shift(timeline, marks, p_off, 15.0, rebuild=False)
    assert result.unchanged_fraction == 1.0
    for beat, original in zip(result.timeline.beats, timeline.beats, strict=True):
        np.testing.assert_array_equal(beat.node_pos, original.node_pos)


def test_template_landmarks_follow_the_nearest_record_r_peak() -> None:
    timeline, _ = make_timeline()
    peaks = np.array([b.r_peak / FS + 0.004 for b in timeline.beats[:-1]])
    out = edits.template_landmarks(timeline, peaks, np.array([-150.0, 40.0]))
    for beat, row, peak in zip(timeline.beats[:-1], out[:-1], peaks, strict=True):
        np.testing.assert_allclose(row, (peak + np.array([-0.15, 0.04])) * FS - beat.start)
    last = timeline.beats[-1]
    if abs(last.r_peak / FS - peaks[-1]) > 0.06:
        assert np.isnan(out[-1]).all()


def deflection(beat: Beat, lo: float, hi: float) -> tuple[np.ndarray, np.ndarray]:
    """Positions strictly inside (lo, hi) and their amplitude minus the chord between the ends."""
    amp = beat.amp.astype(np.float64)
    inside = (beat.node_pos > lo) & (beat.node_pos < hi)
    ends = np.interp([lo, hi], beat.node_pos, amp)
    pos = beat.node_pos[inside]
    return pos, amp[inside] - np.interp(pos, [lo, hi], ends)


def donor_timeline(spans=(250, 270, 230, 260, 240)) -> tuple[ExamTimeline, np.ndarray]:
    timeline, marks = make_timeline(spans)
    beats = [
        replace(b, amp=(-2.0 * b.amp + 0.05 * b.index).astype(np.float32)) for b in timeline.beats
    ]
    return timeline.with_beats(beats), marks


@pytest.mark.parametrize("region", ["pr", "qrs"])
def test_graft_lays_the_donor_deflection_on_the_recipient_line_and_keeps_the_rest(
    region: str,
) -> None:
    recipient, marks = make_timeline()
    donor_tl, donor_marks = donor_timeline()
    a, b = edits.REGION_BOUNDS[region]
    anchor_col = {"pr": 1, "qrs": None}[region]
    donor = edits.graft_donor(donor_tl, donor_marks, region)
    template = donor_tl.beats[1]
    t_anchor = template.r_local if anchor_col is None else donor_marks[1][anchor_col]
    d_pos, d_def = deflection(template, donor_marks[1][a], donor_marks[1][b])
    result = edits.graft_region(recipient, marks, donor)
    assert result.unchanged_fraction == 0.0
    for beat, original, m in zip(result.timeline.beats, recipient.beats, marks, strict=True):
        anchor = original.r_local if anchor_col is None else m[anchor_col]
        lo, hi = m[a], m[b]
        placed = d_pos - t_anchor + anchor
        line = np.interp(placed, [lo, hi], np.interp([lo, hi], original.node_pos, original.amp))
        got = np.interp(placed, beat.node_pos, beat.amp.astype(np.float64))
        np.testing.assert_allclose(got, d_def + line, atol=1e-5)
        outside = (original.node_pos < lo) | (original.node_pos > hi)
        kept = np.isin(original.node_pos[outside], beat.node_pos)
        assert kept.all()
        at = np.searchsorted(beat.node_pos, original.node_pos[outside])
        np.testing.assert_array_equal(beat.amp[at], original.amp[outside])
        assert (beat.start, beat.end, beat.r_peak) == (
            original.start,
            original.end,
            original.r_peak,
        )
        assert not np.allclose(got, line, atol=1e-3)


def test_per_beat_graft_gives_each_recipient_beat_the_next_donor_beat() -> None:
    recipient, marks = make_timeline()
    donor_tl, donor_marks = donor_timeline()
    a, b = edits.REGION_BOUNDS["qrs"]
    donor = edits.graft_donor(donor_tl, donor_marks, "qrs", per_beat=True)
    interior_beats = [
        k for k, beat in enumerate(donor_tl.beats) if beat.boundary == BoundaryType.MIDDLE
    ]
    assert len(donor.pos[0]) == len(interior_beats)
    result = edits.graft_region(recipient, marks, donor)
    for j, (beat, original, m) in enumerate(
        zip(result.timeline.beats, recipient.beats, marks, strict=True)
    ):
        k = interior_beats[j % len(interior_beats)]
        source = donor_tl.beats[k]
        d_pos, d_def = deflection(source, donor_marks[k][a], donor_marks[k][b])
        placed = d_pos - source.r_local + original.r_local
        lo, hi = m[a], m[b]
        line = np.interp(placed, [lo, hi], np.interp([lo, hi], original.node_pos, original.amp))
        got = np.interp(placed, beat.node_pos, beat.amp.astype(np.float64))
        np.testing.assert_allclose(got, d_def + line, atol=1e-5)
    template = edits.graft_donor(donor_tl, donor_marks, "qrs")
    assert len(template.pos[0]) == 1


@pytest.mark.parametrize("shift", [-6.0, 4.0, 8.0])
def test_t_shift_moves_the_t_wave_as_a_block_and_keeps_qrs_and_beat_ends(shift: float) -> None:
    timeline, marks = make_timeline()
    result = edits.t_shift(timeline, marks, shift, rebuild=False)
    assert result.unchanged_fraction == 0.0
    for beat, original, m in zip(result.timeline.beats, timeline.beats, marks, strict=True):
        assert position_of(beat, original, m[3]) == pytest.approx(m[3] + shift)
        assert position_of(beat, original, m[4]) == pytest.approx(m[4] + shift)
        for j in range(3):
            assert position_of(beat, original, m[j]) == pytest.approx(m[j])
        assert (beat.start, beat.end, beat.r_peak) == (
            original.start,
            original.end,
            original.r_peak,
        )


def test_t_shift_keeps_a_beat_whose_st_segment_would_vanish() -> None:
    timeline, marks = make_timeline()
    result = edits.t_shift(timeline, marks, -(T_ON - QRS_OFF), rebuild=False)
    assert result.unchanged_fraction == 1.0
    for beat, original in zip(result.timeline.beats, timeline.beats, strict=True):
        np.testing.assert_array_equal(beat.node_pos, original.node_pos)


def shaped_beat(lead: int, amp: list[float]) -> Beat:
    values = np.asarray(amp, dtype=np.float32)
    pos = np.arange(values.size, dtype=float) * 3.0
    return Beat(
        lead=lead,
        index=1,
        start=0.0,
        end=float(pos[-1]),
        r_peak=float(pos[values.size // 2]),
        boundary=BoundaryType.MIDDLE,
        polarity=1,
        node_pos=pos,
        amp=values,
        edge_index=build_visibility_graph(values.astype(np.float64)),
    )


def shaped_timeline(*beats: Beat) -> ExamTimeline:
    return ExamTimeline(
        beats=beats,
        fs=FS,
        max_gap_samples=24,
        node_features=("amplitude", "t_norm_beat"),
        edge_attr_names=("delta_t", "delta_y"),
        labels=np.zeros(6, dtype=np.uint8),
    )


RSR = [0.0, 0.0, 0.3, -0.5, 1.0, 0.0, 0.0]
NOTCHED = [0.0, 0.0, 1.0, 0.8, 1.1, 0.0, 0.0]


@pytest.mark.parametrize(
    ("amp", "tau", "removed"),
    [(RSR, 0.25, []), (RSR, 0.5, []), (RSR, 1.0, [2, 3]), (NOTCHED, 0.25, [2, 3])],
)
def test_collapse_extrema_removes_the_secondary_peak_and_keeps_the_main_one(
    amp: list[float], tau: float, removed: list[int]
) -> None:
    timeline = shaped_timeline(shaped_beat(6, amp), shaped_beat(1, amp))
    bounds = np.array([[1.5, 16.5], [1.5, 16.5]])
    mask, main = edits.collapse_extrema(timeline, bounds, (6,), tau)
    n = len(amp)
    assert np.flatnonzero(mask[:n]).tolist() == removed
    assert np.flatnonzero(main[:n]).tolist() == [4]
    assert not mask[n:].any() and not main[n:].any()
    out = edits.interpolate_nodes(timeline, mask)
    np.testing.assert_array_equal(
        out.beats[0].amp[out.beats[0].node_pos == 12.0], [np.float32(amp[4])]
    )


@pytest.mark.parametrize("scale", [0.1, 10.0])
def test_collapse_extrema_scales_tau_with_the_window_amplitude(scale: float) -> None:
    amp = [a * scale for a in RSR]
    timeline = shaped_timeline(shaped_beat(6, amp))
    bounds = np.array([[1.5, 16.5]])
    for tau, removed in ((0.5, []), (1.0, [2, 3])):
        mask, _ = edits.collapse_extrema(timeline, bounds, (6,), tau)
        assert np.flatnonzero(mask).tolist() == removed


def test_collapse_extrema_never_removes_the_main_peak_even_when_its_pair_is_smallest() -> None:
    timeline = shaped_timeline(shaped_beat(6, [0.0, 0.5, 0.45, 1.0, 0.99, 1.2, 0.0]))
    mask, main = edits.collapse_extrema(timeline, np.array([[1.5, 13.5]]), (6,), 0.25)
    assert np.flatnonzero(main).tolist() == [3]
    assert np.flatnonzero(mask).tolist() == [1, 2]


def test_matched_nodes_take_the_target_count_from_other_window_nodes() -> None:
    amp = [0.0, 0.05, 0.0, 0.3, -0.5, 1.0, -0.2, 0.4, -0.3, 0.0, 0.0]
    timeline = shaped_timeline(shaped_beat(6, amp), shaped_beat(7, amp))
    bounds = np.array([[1.5, 25.5], [1.5, 25.5]])
    target, main = edits.collapse_extrema(timeline, bounds, (6, 7), 0.1)
    picked, short = edits.matched_window_nodes(
        timeline, bounds, target, main, np.random.default_rng(0)
    )
    n = len(amp)
    window = np.tile((np.arange(n) * 3.0 > 1.5) & (np.arange(n) * 3.0 < 25.5), 2)
    assert target.any() and short == 0
    for k in range(2):
        assert picked[k * n : (k + 1) * n].sum() == target[k * n : (k + 1) * n].sum()
    assert not (picked & (target | main)).any()
    assert not (picked & ~window).any()
