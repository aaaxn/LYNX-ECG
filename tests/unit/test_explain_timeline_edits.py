"""Counterfactual edits of a synthetic exam: exact intervals, and graphs checked against ts2vg."""

from __future__ import annotations

from collections.abc import Sequence
from itertools import pairwise

import numpy as np
import pytest
import torch
from ts2vg import NaturalVG

from lynx_ecg.config.training import SubgraphRepresentationConfig
from lynx_ecg.data.beats import BoundaryType
from lynx_ecg.explain.regions import REGION_WINDOWS
from lynx_ecg.explain.timeline import (
    BEAT_FEATURE_NAMES,
    Beat,
    Edit,
    ExamTimeline,
    equalize_rr,
    exam_inputs,
    interval_preserving_rate,
    measured_heart_rate_bpm,
    measured_rr_cv,
    rebuild_visibility,
    scale_segment_fixed_hr,
    shuffled_beats,
    template_beats,
    uniform_rate,
)

pytestmark = pytest.mark.unit

FS = 500.0
FEATURE = {name: i for i, name in enumerate(BEAT_FEATURE_NAMES)}
LANDMARKS_S = np.array([-0.20, -0.04, 0.05, 0.15, 0.30])
SEGMENTS = {"pr": (0, 1), "qrs": (1, 2), "t": (3, 4)}
RR_S = (1.0, 1.2, 1.1, 1.3, 1.05, 1.15, 1.25)


def make_timeline(rr_s: Sequence[float] = RR_S, *, n_leads: int = 2, seed: int = 0) -> ExamTimeline:
    """Gapless beats with a node on every landmark and fixed-window bound."""
    rng = np.random.default_rng(seed)
    r = 300.0 + np.concatenate([[0.0], np.cumsum(np.asarray(rr_s) * FS)])
    splits = r[:-1] + np.rint(0.5 * np.diff(r))
    starts = np.concatenate([[0.0], splits])
    ends = np.concatenate([splits - 1.0, [r[-1] + 0.6 * FS]])
    boundary = [BoundaryType.FIRST, *[BoundaryType.MIDDLE] * (r.size - 2), BoundaryType.LAST]
    beats = []
    for lead in range(n_leads):
        for b in range(r.size):
            span, r_local = ends[b] - starts[b], r[b] - starts[b]
            bounds = [v for window in REGION_WINDOWS.values() for v in window]
            pos = np.concatenate(
                [
                    [0.0, span, r_local],
                    r_local + FS * np.concatenate([LANDMARKS_S, bounds]),
                    np.rint(rng.uniform(0, span, 30)),
                ]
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
                    edge_index=rebuild_visibility(pos, amp.astype(np.float64)),
                )
            )
    return ExamTimeline(
        beats=tuple(beats),
        fs=FS,
        node_features=("amplitude", "dt_consecutive"),
        edge_attr_names=("delta_t", "delta_y"),
        representation=SubgraphRepresentationConfig(),
    )


def landmarks_for(timeline: ExamTimeline) -> np.ndarray:
    return np.stack([b.r_local + LANDMARKS_S * FS for b in timeline.beats])


def dual_visibility(t: np.ndarray, y: np.ndarray) -> set[tuple[int, int]]:
    """Independent reference: ts2vg's natural graph of the signal and of its mirror."""
    return {
        (min(a, b), max(a, b))
        for values in (y, -y)
        for a, b in NaturalVG().build(values, xs=t).edges
    }


def node_at(beat: Beat, local: float) -> int:
    k = int(np.argmin(np.abs(beat.node_pos - local)))
    assert abs(beat.node_pos[k] - local) < 1e-9
    return k


def lead_beats(timeline: ExamTimeline, lead: int) -> list[Beat]:
    return [b for b in timeline.beats if b.lead == lead]


def interior(timeline: ExamTimeline) -> list[int]:
    return [k for k, b in enumerate(timeline.beats) if b.boundary == BoundaryType.MIDDLE]


def assert_valid(timeline: ExamTimeline) -> None:
    for lead in {b.lead for b in timeline.beats}:
        for a, b in pairwise(lead_beats(timeline, lead)):
            assert a.end < b.start
    for b in timeline.beats:
        assert b.start <= b.r_peak <= b.end
        assert np.all(np.diff(b.node_pos) > 0) and b.node_pos[-1] <= b.span + 1e-9
        edges = set(map(tuple, b.edge_index.T.tolist()))
        assert edges == dual_visibility(b.node_pos, b.amp.astype(np.float64))


def test_heart_rate_rr_cv_and_feasibility() -> None:
    timeline = make_timeline()
    assert measured_heart_rate_bpm(timeline) == pytest.approx(60.0 / np.median(RR_S))
    assert measured_rr_cv(timeline) == pytest.approx(np.std(RR_S) / np.mean(RR_S))
    single = timeline.with_beats(timeline.beats[:1])
    assert np.isnan(measured_heart_rate_bpm(single))
    assert Edit(timeline, 10, 1).feasible and not Edit(timeline, 10, 2).feasible
    assert not Edit(timeline, 0, 0).feasible and Edit(timeline).feasible


def test_equalize_and_uniform_rate_hit_exact_intervals() -> None:
    timeline = make_timeline()
    hr = measured_heart_rate_bpm(timeline)
    equal = equalize_rr(timeline)
    assert_valid(equal)
    assert measured_rr_cv(equal) < 1e-12
    assert measured_heart_rate_bpm(equal) == pytest.approx(hr)
    features = exam_inputs(equal)["beat_feat"].numpy()
    for name in ("rr_prev", "rr_next", "beat_span"):
        np.testing.assert_allclose(features[interior(equal), FEATURE[name]], 60.0 / hr, rtol=1e-6)

    fast = uniform_rate(timeline, 90.0)
    assert_valid(fast)
    assert measured_heart_rate_bpm(fast) == pytest.approx(90.0)
    torch.testing.assert_close(exam_inputs(fast)["x"][:, 0], exam_inputs(timeline)["x"][:, 0])


def test_shuffled_and_template_beats_keep_the_boundary_beats() -> None:
    timeline = make_timeline()
    shuffled = shuffled_beats(timeline, np.random.default_rng(3))
    orders = []
    for lead in (0, 1):
        old, new = lead_beats(timeline, lead), lead_beats(shuffled, lead)
        source = {b.amp.tobytes(): b.index for b in old}
        order = [source[b.amp.tobytes()] for b in new]
        assert (
            order[0] == 0 and order[-1] == len(old) - 1 and sorted(order) == list(range(len(old)))
        )
        orders.append(order)
    assert orders[0] == orders[1] != list(range(len(orders[0])))

    plain, keep_rr = template_beats(timeline), template_beats(timeline, keep_rr=True)
    for edited in (shuffled, plain, keep_rr):
        assert_valid(edited)
    for lead in (0, 1):
        inner = lead_beats(plain, lead)[1:-1]
        median = np.median([b.span for b in lead_beats(timeline, lead)[1:-1]])
        template = min(lead_beats(timeline, lead)[1:-1], key=lambda b: abs(b.span - median))
        assert {b.span for b in inner} == {template.span}
        assert {b.amp.tobytes() for b in inner} == {template.amp.tobytes()}
    np.testing.assert_allclose(
        [b.r_peak for b in keep_rr.beats], [b.r_peak for b in timeline.beats], atol=1e-9
    )


def test_interval_preserving_rate_keeps_p_to_t_and_reaches_the_target() -> None:
    timeline = make_timeline()
    marks = landmarks_for(timeline)
    result = interval_preserving_rate(timeline, marks, 75.0)
    out = result.timeline
    assert (result.n_asked, result.n_unchanged, result.feasible) == (12, 0, True)
    assert_valid(out)
    for k, (before, after) in enumerate(zip(timeline.beats, out.beats, strict=True)):
        ends = [node_at(before, marks[k, 0]), node_at(before, marks[k, 4])]
        np.testing.assert_allclose(
            np.diff(after.node_pos[ends]), np.diff(before.node_pos[ends]), atol=1e-9
        )
        if before.boundary == BoundaryType.MIDDLE:
            assert (out.beats[k + 1].start - after.start) / FS == pytest.approx(60.0 / 75.0)
    assert measured_heart_rate_bpm(out) == pytest.approx(75.0)


def test_interval_preserving_rate_reports_what_it_could_not_edit() -> None:
    timeline = make_timeline()
    marks = landmarks_for(timeline)
    fast = interval_preserving_rate(timeline, marks, 220.0)
    assert (fast.n_asked, fast.n_unchanged, fast.feasible) == (12, 12, False)

    marks[2, 0] = np.nan
    marks[3, [1, 2]] = marks[3, [2, 1]]
    partial = interval_preserving_rate(timeline, marks, 70.0)
    assert partial.n_unchanged == 4
    np.testing.assert_array_equal(partial.timeline.beats[2].node_pos, timeline.beats[2].node_pos)
    peaks = [[b.r_peak for b in lead_beats(partial.timeline, lead)] for lead in (0, 1)]
    np.testing.assert_allclose(peaks[0], peaks[1], atol=1e-9)

    two = make_timeline((1.0,))
    result = interval_preserving_rate(two, landmarks_for(two), 100.0)
    assert (result.n_asked, result.unchanged_fraction, result.feasible) == (0, 1.0, False)


@pytest.mark.parametrize("use_landmarks", [True, False])
@pytest.mark.parametrize("factor", [1.3, 0.7])
@pytest.mark.parametrize("segment", ["pr", "qrs", "t"])
def test_scale_segment_scales_only_the_segment_at_fixed_heart_rate(
    segment: str, factor: float, use_landmarks: bool
) -> None:
    timeline = make_timeline((1.2, 1.4, 1.3, 1.5, 1.25, 1.35, 1.45))
    marks = landmarks_for(timeline) if use_landmarks else None
    result = scale_segment_fixed_hr(timeline, segment, factor, landmarks=marks)
    out = result.timeline
    assert (result.n_asked, result.n_unchanged) == (len(interior(timeline)), 0)
    assert_valid(out)
    intact, edited = exam_inputs(timeline), exam_inputs(out)
    assert torch.equal(edited["beat_feat"], intact["beat_feat"])
    assert torch.equal(edited["beat_rpeak_t"], intact["beat_rpeak_t"])
    for k in interior(timeline):
        before, after = timeline.beats[k], out.beats[k]
        if marks is None:
            lo, hi = (before.r_local + FS * v for v in REGION_WINDOWS[segment])
        else:
            lo, hi = (marks[k, c] for c in SEGMENTS[segment])
        i_lo, i_hi = node_at(before, lo), node_at(before, hi)
        assert after.node_pos[i_hi] - after.node_pos[i_lo] == pytest.approx(factor * (hi - lo))
        assert after.node_pos[node_at(before, before.r_local)] == pytest.approx(before.r_local)
        if segment == "qrs" and marks is not None:
            for first, last in ((0, 1), (3, 4)):
                ends = [node_at(before, marks[k, first]), node_at(before, marks[k, last])]
                np.testing.assert_allclose(
                    np.diff(after.node_pos[ends]), np.diff(before.node_pos[ends]), atol=1e-9
                )


def test_scale_segment_leaves_beats_without_room_or_landmarks() -> None:
    timeline = make_timeline()
    marks = landmarks_for(timeline)
    big = scale_segment_fixed_hr(timeline, "t", 5.0, landmarks=marks)
    assert big.n_unchanged == big.n_asked and not big.feasible

    marks[1, 3] = np.nan
    marks[2, 3], marks[2, 4] = marks[2, 4], marks[2, 3]
    partial = scale_segment_fixed_hr(timeline, "t", 1.2, landmarks=marks)
    assert partial.n_unchanged == 2
    assert partial.timeline.beats[1] is timeline.beats[1]
