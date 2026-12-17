from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
import torch

from explain.delineation import (
    LANDMARK_NAMES,
    PAPER_PROMINENCE_CONFIG,
    DelineationFailure,
    ExamDelineation,
    ProminenceConfig,
    adapt_neurokit_waves,
    delineate_exam,
    delineated_region_masks,
    fixed_common_support_masks,
    landmarks_array,
)
from explain.region_intervention import fixed_region_masks
from explain.timeline import Beat, ExamTimeline, to_data

pytestmark = pytest.mark.unit

FS = 500
RR_S = 0.8
N_BEATS = 8
PRE_R = 200


def _gauss(t: np.ndarray, mu: float, sigma: float, amp: float) -> np.ndarray:
    return amp * np.exp(-0.5 * ((t - mu) / sigma) ** 2)


def _synthetic_lead() -> tuple[np.ndarray, list[int]]:
    n = int(FS * RR_S * (N_BEATS + 1))
    t = np.arange(n) / FS
    sig = np.zeros(n)
    r_times = [RR_S * (k + 0.75) for k in range(N_BEATS)]
    for r in r_times:
        sig += _gauss(t, r - 0.16, 0.02, 0.15)
        sig += _gauss(t, r - 0.02, 0.008, -0.1)
        sig += _gauss(t, r, 0.01, 1.0)
        sig += _gauss(t, r + 0.025, 0.008, -0.2)
        sig += _gauss(t, r + 0.28, 0.04, 0.3)
    return sig, [round(r * FS) for r in r_times]


def _timeline(
    r_peaks: list[int],
    leads: tuple[tuple[int, int], ...],
    *,
    nodes_per_beat: int = 40,
) -> ExamTimeline:
    beats = []
    for lead, polarity in leads:
        for k, r in enumerate(r_peaks):
            start, end = r - PRE_R, r + PRE_R
            pos = np.round(np.linspace(0, end - start, nodes_per_beat))
            beats.append(
                Beat(
                    lead=lead,
                    index=k,
                    start=float(start),
                    end=float(end),
                    r_peak=float(r),
                    boundary=0,
                    polarity=polarity,
                    node_pos=pos,
                    amp=np.sin(pos / 20.0).astype(np.float32),
                    edge_index=np.stack(
                        [np.arange(nodes_per_beat - 1), np.arange(1, nodes_per_beat)]
                    ).astype(np.int64),
                )
            )
    return ExamTimeline(
        beats=tuple(beats),
        fs=float(FS),
        node_features=("amplitude", "t_norm_beat"),
        edge_attr_names=("delta_t", "delta_y"),
        labels=np.zeros(6, dtype=np.uint8),
    )


@pytest.fixture(scope="module")
def synthetic():
    lead, r_peaks = _synthetic_lead()
    signal = np.stack([lead, -lead, lead])
    timeline = _timeline(r_peaks, ((0, 1), (1, -1)))
    return signal, timeline, delineate_exam(signal, FS, timeline, exam_id="e1")


def test_paper_prominence_config_maps_to_neurokit_kwargs() -> None:
    assert PAPER_PROMINENCE_CONFIG.to_nk_kwargs() == {
        "max_qrs_interval": 204,
        "max_pr_interval": 500,
        "max_r_rise_time": 200,
        "typical_st_segment": 164,
        "max_p_basepoint_interval": 100,
        "max_r_basepoint_interval": 250,
        "max_t_basepoint_interval": 200,
    }
    for bad in (0, -5, 1.5, True):
        with pytest.raises(ValueError, match="positive integer"):
            ProminenceConfig(max_qrs_interval=bad)  # ty: ignore[invalid-argument-type]


def test_delineate_exam_finds_ordered_landmarks_and_inverts_negative_leads(synthetic) -> None:
    _, timeline, delin = synthetic
    assert delin.exam_id == "e1" and delin.sampling_rate == FS
    assert [(b.lead, b.beat_index) for b in delin.beats] == [
        (b.lead, b.index) for b in timeline.beats
    ]
    assert delin.complete_fraction == 1.0
    assert delin.region_availability_fractions == {"pr": 1.0, "qrs": 1.0, "t": 1.0}
    for beat in delin.beats:
        assert beat.failures == ()
        assert beat.p_onset is not None and beat.qrs_onset is not None
        assert beat.qrs_offset is not None and beat.t_onset is not None
        assert beat.t_offset is not None
        assert (
            beat.p_onset
            < beat.qrs_onset
            < beat.r_peak_sample
            < beat.qrs_offset
            < beat.t_onset
            < beat.t_offset
        )

    rel_ms = (landmarks_array(delin, timeline) - PRE_R) * 1000.0 / FS
    truth_ms = np.array([-210.0, -36.0, 41.0, 180.0, 380.0])
    assert np.all(np.abs(rel_ms - truth_ms) < 20.0), rel_ms[0]
    n = N_BEATS
    np.testing.assert_array_equal(rel_ms[:n], rel_ms[n:])


def test_wrong_polarity_changes_delineation_so_inversion_is_load_bearing(synthetic) -> None:
    signal, timeline, delin = synthetic
    wrong = timeline.with_beats(
        [replace(b, polarity=1) if b.lead == 1 else b for b in timeline.beats]
    )
    wrong_delin = delineate_exam(signal, FS, wrong)
    n = N_BEATS
    assert wrong_delin.beats[:n] == delin.beats[:n]
    assert not np.array_equal(
        landmarks_array(wrong_delin, wrong)[n:],
        landmarks_array(delin, timeline)[n:],
        equal_nan=True,
    )


def test_single_beat_lead_reports_explicit_delineator_error_without_fallback(synthetic) -> None:
    signal, timeline, _ = synthetic
    single = timeline.with_beats([timeline.beats[0]])
    delin = delineate_exam(signal, FS, single)
    (beat,) = delin.beats
    assert beat.failures == (DelineationFailure.DELINEATOR_ERROR,)
    assert not (beat.complete or beat.pr_available or beat.qrs_available or beat.t_available)
    assert all(getattr(beat, name) is None for name in LANDMARK_NAMES)
    masks = delineated_region_masks(delin, single, rule="per_region")
    assert not (masks.pr.any() or masks.qrs.any() or masks.t.any())
    assert np.isnan(landmarks_array(delin, single)).all()


def test_delineate_exam_validates_inputs(synthetic) -> None:
    signal, timeline, _ = synthetic
    with pytest.raises(ValueError, match=r"timeline\.fs"):
        delineate_exam(signal, FS + 1, timeline)
    with pytest.raises(ValueError, match=r"\[n_leads, n_samples\]"):
        delineate_exam(signal[0], FS, timeline)
    bad = signal.copy()
    bad[0, 3] = np.nan
    with pytest.raises(ValueError, match="finite"):
        delineate_exam(bad, FS, timeline)
    with pytest.raises(ValueError, match="outside signal leads"):
        delineate_exam(signal[:1], FS, timeline)


_WAVES = {
    "ECG_P_Onsets": [60, 160],
    "ECG_R_Onsets": [80, 180],
    "ECG_R_Offsets": [120, 220],
    "ECG_T_Onsets": [140, 240],
    "ECG_T_Offsets": [170, 270],
}


def _two_beats() -> list[Beat]:
    """Beat 0 spans samples [50, 179] (R=100); beat 1 spans [150, 279] (R=200)."""
    return [
        Beat(0, k, float(start), float(start + 129), float(start + 50), 0, 1,
             np.arange(0.0, 130.0, 10.0), np.zeros(13, np.float32), np.zeros((2, 0), np.int64))
        for k, start in enumerate((50, 150))
    ]  # fmt: skip


def test_adapter_reports_missing_invalid_outside_and_ordering_reasons() -> None:
    waves = {k: list(v) for k, v in _WAVES.items()}
    waves["ECG_P_Onsets"][0] = np.nan
    waves["ECG_R_Offsets"][1] = 190
    waves["ECG_T_Offsets"][0] = 170.5
    waves["ECG_T_Onsets"][1] = 290
    beats = adapt_neurokit_waves(waves, _two_beats())

    b0, b1 = beats
    assert b0.failures == (
        DelineationFailure.MISSING_P_ONSET,
        DelineationFailure.INVALID_T_OFFSET_SAMPLE,
    )
    assert (b0.pr_available, b0.qrs_available, b0.t_available) == (False, True, False)
    assert b0.p_onset is None and b0.t_offset is None and b0.qrs_offset == 120

    assert b1.failures == (
        DelineationFailure.T_ONSET_OUTSIDE_BEAT,
        DelineationFailure.QRS_OFFSET_NOT_AFTER_R_PEAK,
    )
    assert b1.t_onset is None and b1.t_offset == 270
    assert (b1.pr_available, b1.qrs_available, b1.t_available) == (True, False, False)
    assert not b0.complete and not b1.complete


def test_adapter_rejects_missing_keys_and_length_mismatch_for_every_beat() -> None:
    waves = {k: list(v) for k, v in _WAVES.items()}
    del waves["ECG_T_Onsets"]
    waves["ECG_P_Onsets"] = [60]
    for beat in adapt_neurokit_waves(waves, _two_beats()):
        assert DelineationFailure.MISSING_T_ONSET_OUTPUT in beat.failures
        assert DelineationFailure.P_ONSET_OUTPUT_LENGTH_MISMATCH in beat.failures
        assert not beat.pr_available and not beat.t_available and beat.qrs_available


def test_qrs_t_overlap_blocks_t_but_keeps_qrs() -> None:
    waves = {k: list(v) for k, v in _WAVES.items()}
    waves["ECG_R_Offsets"][0] = 145
    b0 = adapt_neurokit_waves(waves, _two_beats())[0]
    assert b0.failures == (DelineationFailure.QRS_OFFSET_NOT_BEFORE_T_ONSET,)
    assert (b0.pr_available, b0.qrs_available, b0.t_available) == (True, True, False)


def _manual_delineation(timeline: ExamTimeline) -> ExamDelineation:
    """Beat 0 complete, beat 1 missing P, beat 2 QRS/T overlap; landmarks hit node samples."""
    beats = []
    for b in timeline.beats:
        r = int(b.r_peak)
        marks = {
            "p_onset": r - 120,
            "qrs_onset": r - 20,
            "qrs_offset": r + 30,
            "t_onset": r + 80,
            "t_offset": r + 160,
        }
        if b.index == 1:
            del marks["p_onset"]
        if b.index == 2:
            marks["qrs_offset"] = r + 90
        beats.extend(
            adapt_neurokit_waves(
                {
                    "ECG_P_Onsets": [marks.get("p_onset", np.nan)],
                    "ECG_R_Onsets": [marks["qrs_onset"]],
                    "ECG_R_Offsets": [marks["qrs_offset"]],
                    "ECG_T_Onsets": [marks["t_onset"]],
                    "ECG_T_Offsets": [marks["t_offset"]],
                },
                [b],
            )
        )
    return ExamDelineation(exam_id="m", sampling_rate=FS, beats=tuple(beats))


@pytest.fixture
def manual():
    r_peaks = [300 + 400 * k for k in range(4)]
    timeline = _timeline(r_peaks, ((0, 1),), nodes_per_beat=41)
    return timeline, _manual_delineation(timeline)


def test_delineated_masks_are_disjoint_ordered_and_keep_unavailable_units_intact(manual) -> None:
    timeline, delin = manual
    assert [b.complete for b in delin.beats] == [True, False, False, True]
    assert delin.beats[1].failures == (DelineationFailure.MISSING_P_ONSET,)
    assert delin.complete_fraction == 0.5
    assert delin.region_availability_fractions == {"pr": 0.75, "qrs": 1.0, "t": 0.75}
    n_nodes = to_data(timeline).x.shape[0]
    masks = delineated_region_masks(delin, timeline)
    for mask in (masks.pr, masks.qrs, masks.t):
        assert mask.shape == (n_nodes,) and mask.dtype == torch.bool
    per_beat = masks.pr.view(4, 41), masks.qrs.view(4, 41), masks.t.view(4, 41)
    for mask in per_beat:
        assert not mask[1].any() and not mask[2].any()

    s = timeline.beats[0].start + timeline.beats[0].node_pos
    r = timeline.beats[0].r_peak
    pr, qrs, t = (m[0].numpy() for m in per_beat)
    np.testing.assert_array_equal(pr, (s >= r - 120) & (s < r - 20))
    np.testing.assert_array_equal(qrs, (s >= r - 20) & (s <= r + 30))
    np.testing.assert_array_equal(t, (s >= r + 80) & (s <= r + 160))
    boundary = int(np.flatnonzero(s == r - 20)[0])
    assert qrs[boundary] and not pr[boundary]

    per_region = delineated_region_masks(delin, timeline, rule="per_region")
    pr2, qrs2, t2 = (m.view(4, 41) for m in (per_region.pr, per_region.qrs, per_region.t))
    assert not pr2[1].any() and qrs2[1].any() and t2[1].any()
    assert pr2[2].any() and qrs2[2].any() and not t2[2].any()
    assert torch.equal(pr2[0], per_beat[0][0])


def test_fixed_common_support_shares_exactly_the_available_units(manual) -> None:
    timeline, delin = manual
    node_rpeak_t = to_data(timeline).node_rpeak_t
    for rule in ("beat_complete", "per_region"):
        delineated = delineated_region_masks(delin, timeline, rule=rule)
        fixed = fixed_common_support_masks(delin, timeline, node_rpeak_t, rule=rule)
        unrestricted = fixed_region_masks(node_rpeak_t)
        for region in ("pr", "qrs", "t"):
            f, d = getattr(fixed, region), getattr(delineated, region)
            u = getattr(unrestricted, region)
            assert torch.equal(f, u & f)
            units_f = f.view(4, 41).any(dim=1)
            units_d = d.view(4, 41).any(dim=1)
            assert torch.equal(units_f, units_d), (rule, region)
    with pytest.raises(ValueError, match="node_rpeak_t"):
        fixed_common_support_masks(delin, timeline, node_rpeak_t[:-1])


def test_landmarks_array_is_beat_local_and_nan_when_unavailable(manual) -> None:
    timeline, delin = manual
    arr = landmarks_array(delin, timeline)
    assert arr.shape == (4, 5) and arr.dtype == np.float64
    np.testing.assert_array_equal(arr[0], [80.0, 180.0, 230.0, 280.0, 360.0])
    assert np.isnan(arr[1, 0]) and not np.isnan(arr[1, 1:]).any()
    np.testing.assert_array_equal(arr[2, :3], [80.0, 180.0, 290.0])
    assert np.isnan(arr[2, 3:]).all()


def test_masks_reject_a_delineation_from_another_timeline(manual) -> None:
    timeline, delin = manual
    shifted = timeline.with_beats(
        [replace(b, r_peak=b.r_peak + 1) if b.index == 3 else b for b in timeline.beats]
    )
    with pytest.raises(ValueError, match="does not match"):
        delineated_region_masks(delin, shifted)
    with pytest.raises(ValueError, match="beats"):
        landmarks_array(delin, timeline.with_beats(timeline.beats[:2]))


def test_empty_delineation_fractions_are_nan() -> None:
    empty = ExamDelineation(exam_id="", sampling_rate=FS, beats=())
    assert np.isnan(empty.complete_fraction)
    assert all(np.isnan(v) for v in empty.region_availability_fractions.values())


def test_delineate_exam_preserves_landmark_at_sample_zero() -> None:
    import neurokit2 as nk

    from dataset.beats import BoundaryType

    fs = 300
    sim = nk.ecg_simulate(duration=10, sampling_rate=fs, heart_rate=70, random_state=0)
    _, info = nk.ecg_peaks(sim, sampling_rate=fs)
    rpeaks = np.asarray(info["ECG_R_Peaks"], dtype=np.int64)
    shift = int(rpeaks[0]) - 60
    sig = np.asarray(sim[shift:], dtype=np.float64)
    peaks = rpeaks - shift
    peaks = peaks[peaks < sig.size]
    mids = (peaks[:-1] + peaks[1:]) // 2
    starts = np.concatenate([[0], mids])
    ends = np.concatenate([mids - 1, [sig.size - 1]])
    beats = []
    for i, (s, e, r) in enumerate(zip(starts, ends, peaks, strict=True)):
        pos = np.linspace(0.0, float(e - s), 16)
        beats.append(
            Beat(
                lead=0,
                index=i,
                start=float(s),
                end=float(e),
                r_peak=float(r),
                boundary=int(
                    BoundaryType.FIRST
                    if i == 0
                    else BoundaryType.LAST
                    if i == len(peaks) - 1
                    else BoundaryType.MIDDLE
                ),
                polarity=1,
                node_pos=pos,
                amp=np.zeros(pos.size, dtype=np.float32),
                edge_index=np.empty((2, 0), dtype=np.int64),
            )
        )
    timeline = ExamTimeline(
        beats=tuple(beats),
        fs=float(fs),
        node_features=("amplitude", "t_norm_beat"),
        edge_attr_names=("delta_t", "delta_y"),
        labels=np.zeros(6, dtype=np.uint8),
    )
    delin = delineate_exam(sig[None, :], fs, timeline, exam_id="sample0")
    assert delin.delineator_error_beats == 0
    assert delin.beats[0].p_onset == 0
    assert delin.complete_fraction > 0.8
