"""Integration tests for polarity-aware R-peak detection on synthetic ECG.

Note on synthetic-data polarity:

``nk.ecg_simulate`` produces ECG-like waveforms whose absolute amplitude is
sometimes larger at the S-wave trough than at the R-peak. The scoring
function in :func:`dataset.rpeaks.detect_rpeaks` uses anchor amplitude
as a tie-breaker, so on these synthetic signals ``polarity_mode='auto'``
may legitimately pick ``-1`` even though the morphology is "clean".

The tests below therefore avoid pinning the auto-selected polarity to a
specific sign on synthetic data. Instead, they verify the contract:

1. Both polarities are always tested.
2. The peaks returned for ``y`` and ``-y`` are the same (symmetry).
3. The auto-selected polarity for ``y`` and ``-y`` are opposite signs.
"""

from __future__ import annotations

import numpy as np
import pytest

from dataset.rpeaks import RPeakResult, detect_rpeaks

pytestmark = pytest.mark.integration


def test_clean_signal_succeeds(synthetic_ecg_clean):
    res = detect_rpeaks(synthetic_ecg_clean, sampling_rate=400)
    assert isinstance(res, RPeakResult)
    assert res.polarity in (1, -1)
    assert res.peaks.dtype == np.int64
    assert res.peaks.size >= 8
    assert np.all(np.diff(res.peaks) > 0)
    assert int(res.peaks.min()) >= 0
    assert int(res.peaks.max()) < synthetic_ecg_clean.size


def test_polarity_auto_y_and_minus_y_yield_same_peaks(synthetic_ecg_clean):
    pos = detect_rpeaks(synthetic_ecg_clean, sampling_rate=400)
    neg = detect_rpeaks(-synthetic_ecg_clean, sampling_rate=400)
    assert isinstance(pos, RPeakResult)
    assert isinstance(neg, RPeakResult)
    np.testing.assert_array_equal(pos.peaks, neg.peaks)
    assert pos.polarity == -neg.polarity


def test_noisy_signal_still_detected(synthetic_ecg_noisy):
    res = detect_rpeaks(synthetic_ecg_noisy, sampling_rate=400)
    assert isinstance(res, RPeakResult)
    assert res.peaks.size >= 5


def test_500hz_signal(synthetic_ecg_500hz):
    """10 s simulated at 70 bpm: every beat is found once and the rate reads 70 bpm."""
    res = detect_rpeaks(synthetic_ecg_500hz, sampling_rate=500)
    assert isinstance(res, RPeakResult)
    assert 11 <= res.peaks.size <= 12
    assert np.median(np.diff(res.peaks)) == pytest.approx(500 * 60 / 70, rel=0.05)
    assert res.info["hr_median_bpm"] == pytest.approx(70, rel=0.05)


def test_fast_hr_signal(synthetic_ecg_fast_hr):
    res = detect_rpeaks(synthetic_ecg_fast_hr, sampling_rate=400)
    assert isinstance(res, RPeakResult)
    assert res.peaks.size >= 18


def test_alternative_method_hamilton(synthetic_ecg_clean):
    res = detect_rpeaks(synthetic_ecg_clean, sampling_rate=400, method="hamilton2002")
    assert isinstance(res, RPeakResult)
    assert res.peaks.size >= 8
