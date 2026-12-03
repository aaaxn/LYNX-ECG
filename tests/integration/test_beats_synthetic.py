from __future__ import annotations

import numpy as np
import pytest

from dataset.beats import BoundaryType, segment_beats
from dataset.qc import validate_beat_signal
from dataset.rpeaks import detect_rpeaks

pytestmark = pytest.mark.integration


def test_segment_basic_boundaries():
    """Midpoint rule partitions the signal into contiguous, R-peak-anchored spans."""
    spans = segment_beats(signal_length=4000, peaks=np.array([500, 1500, 2500, 3500]))

    assert [s.boundary_type for s in spans] == [
        BoundaryType.FIRST,
        BoundaryType.MIDDLE,
        BoundaryType.MIDDLE,
        BoundaryType.LAST,
    ]
    assert [(s.start_sample, s.end_sample) for s in spans] == [
        (0, 999),
        (1000, 1999),
        (2000, 2999),
        (3000, 3999),
    ]
    assert [s.r_peak_sample for s in spans] == [500, 1500, 2500, 3500]
    assert [s.r_peak_local_idx for s in spans] == [500, 500, 500, 500]


def test_segment_zero_peaks_returns_empty():
    spans = segment_beats(signal_length=4000, peaks=np.array([], dtype=np.int64))
    assert spans == []


def test_segment_one_peak_yields_only_beat():
    spans = segment_beats(signal_length=4000, peaks=np.array([2000], dtype=np.int64))
    assert len(spans) == 1
    s = spans[0]
    assert s.boundary_type == BoundaryType.ONLY_BEAT
    assert s.start_sample == 0
    assert s.end_sample == 3999
    assert s.r_peak_sample == 2000
    assert s.r_peak_local_idx == 2000


def test_segment_two_peaks():
    spans = segment_beats(signal_length=4000, peaks=np.array([1000, 3000], dtype=np.int64))
    assert len(spans) == 2
    a, b = spans
    assert a.boundary_type == BoundaryType.FIRST
    assert b.boundary_type == BoundaryType.LAST
    assert a.start_sample == 0
    assert b.end_sample == 3999
    assert a.end_sample == (1000 + 3000) // 2 - 1
    assert b.start_sample == (1000 + 3000) // 2


def test_segment_beat_qc_passes_for_clean_signal(synthetic_ecg_clean):
    res = detect_rpeaks(synthetic_ecg_clean, sampling_rate=400)
    spans = segment_beats(synthetic_ecg_clean.size, res.peaks)
    sampling_rate = 400
    for s in spans:
        seg = synthetic_ecg_clean[s.start_sample : s.end_sample + 1]
        duration = (s.end_sample - s.start_sample + 1) / sampling_rate
        reason = validate_beat_signal(
            seg,
            duration_seconds=duration,
            rr_range_seconds=(0.25, 2.0),
            min_amplitude=1e-4,
            min_samples=3,
        )
        assert reason is None, f"middle beat failed QC: {reason}"
