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
