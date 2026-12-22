"""Prominence delineation of a synthetic ECG, and the masks built from its landmarks."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from lynx_ecg.config.training import SubgraphRepresentationConfig
from lynx_ecg.explain.delineation import (
    ExamDelineation,
    delineate_exam,
    delineated_region_masks,
    fixed_common_support_masks,
    landmarks_array,
    landmarks_of_waves,
    regions_available,
)
from lynx_ecg.explain.regions import region_masks
from lynx_ecg.explain.timeline import Beat, ExamTimeline

pytestmark = pytest.mark.unit

FS = 500
PRE_R = 200
R_PEAKS = [round(0.8 * (k + 0.75) * FS) for k in range(8)]


def _signal() -> np.ndarray:
    t = np.arange(int(FS * 0.8 * 9)) / FS
    waves = ((-0.16, 0.02, 0.15), (-0.02, 0.008, -0.1), (0, 0.01, 1), (0.025, 0.008, -0.2))
    return sum(
        amp * np.exp(-0.5 * ((t - r / FS - mu) / sigma) ** 2)
        for r in R_PEAKS
        for mu, sigma, amp in (*waves, (0.28, 0.04, 0.3))
    )


def _timeline(polarities: tuple[int, ...] = (1,), r_peaks: list[int] = R_PEAKS) -> ExamTimeline:
    pos = np.arange(0.0, 2 * PRE_R + 1, 10)
    beats = [
        Beat(
            lead=lead,
            index=k,
            start=float(r - PRE_R),
            end=float(r + PRE_R),
            r_peak=float(r),
            boundary=0,
            polarity=polarity,
            node_pos=pos,
            amp=np.zeros(pos.size, dtype=np.float32),
            edge_index=np.empty((2, 0), dtype=np.int64),
        )
        for lead, polarity in enumerate(polarities)
        for k, r in enumerate(r_peaks)
    ]
    return ExamTimeline(tuple(beats), float(FS), (), (), SubgraphRepresentationConfig())


def test_delineation_finds_ordered_landmarks_and_inverts_negative_leads() -> None:
    result = delineate_exam(np.stack([_signal(), -_signal()]), _timeline((1, -1)))
    assert result.delineator_error_beats == 0 and result.complete_fraction > 0.7
    np.testing.assert_allclose(result.marks[:8], result.marks[8:], equal_nan=True)
    for row in result.marks[result.available.all(1)]:
        assert row[0] < row[1] < row[2] < row[3] < row[4]
    single = delineate_exam(np.stack([_signal()]), _timeline(r_peaks=R_PEAKS[:1]))
    assert single.delineator_error_beats == 1 and single.complete_fraction == 0


def test_untrustworthy_outputs_are_dropped_and_orderings_block_their_region() -> None:
    beats = _timeline(r_peaks=[1000, 2000]).beats
    waves = {
        "ECG_P_Onsets": [900, np.nan],
        "ECG_R_Onsets": [980, 1980.5],
        "ECG_R_Offsets": [1030, 100],
        "ECG_T_Onsets": [1020, 2050],
        "ECG_T_Offsets": [1150],
    }
    marks = landmarks_of_waves(waves, beats)
    np.testing.assert_array_equal(marks[0], [900, 980, 1030, 1020, np.nan])
    np.testing.assert_array_equal(marks[1], [np.nan, np.nan, np.nan, 2050, np.nan])
    marks[:, 4] = [1150, 2150]
    assert regions_available(marks, beats).tolist() == [[True, True, False], [False, False, True]]


def test_masks_and_landmarks_follow_the_availability_rule() -> None:
    timeline = _timeline(r_peaks=[1000, 2000])
    marks = np.array([[900, 980, 1030, 1100, 1150], [np.nan, 1980, 2030, 2100, 2150]], float)
    delineation = ExamDelineation(
        marks, regions_available(marks, timeline.beats), np.zeros(2, dtype=bool)
    )
    assert delineation.region_availability_fractions == {"pr": 0.5, "qrs": 1.0, "t": 1.0}
    samples = torch.cat([torch.from_numpy(b.start + b.node_pos) for b in timeline.beats])
    per_region = delineated_region_masks(delineation, timeline, "per_region")
    assert torch.equal(per_region["pr"], (samples >= 900) & (samples < 980))
    assert torch.equal(
        per_region["qrs"],
        ((samples >= 980) & (samples <= 1030)) | ((samples >= 1980) & (samples <= 2030)),
    )
    complete = delineated_region_masks(delineation, timeline, "beat_complete")
    assert not complete["qrs"][41:].any() and complete["qrs"][:41].any()

    fixed = region_masks(
        torch.cat([torch.from_numpy((b.node_pos - PRE_R) / FS) for b in timeline.beats])
    )
    common = fixed_common_support_masks(delineation, timeline, fixed, "beat_complete")
    assert torch.equal(common["t"][:41], fixed["t"][:41]) and not common["t"][41:].any()

    offsets = landmarks_array(delineation, timeline, "per_region")
    np.testing.assert_array_equal(offsets[1], [np.nan, 180, 230, 300, 350])
    assert np.isnan(landmarks_array(delineation, timeline, "beat_complete")[1]).all()
