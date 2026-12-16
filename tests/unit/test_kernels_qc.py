"""The reject rules of the two QC kernels that every build runs."""

from __future__ import annotations

import numpy as np
import pytest

from dataset import kernels as k

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    ("peaks", "signal_length", "code"),
    [
        ([200, 543, 886, 1229, 1572], 4000, k.RPEAK_OK),
        ([100, 200], 4000, k.RPEAK_TOO_FEW_PEAKS),
        ([100, 50, 200], 4000, k.RPEAK_NON_MONOTONIC),
        ([100, 200, 5000], 4000, k.RPEAK_OUT_OF_BOUNDS),
        ([100, 2000, 4000], 4000, k.RPEAK_OUT_OF_BOUNDS),
        ([-1, 100, 200], 4000, k.RPEAK_OUT_OF_BOUNDS),
        ([0, 1600, 3200, 4800], 5000, k.RPEAK_HR_OUT_OF_RANGE),
        ([0, 80, 160, 240], 4000, k.RPEAK_HR_OUT_OF_RANGE),
    ],
)
def test_rpeak_check_gives_the_code_of_the_broken_rule(peaks, signal_length, code):
    signal = np.ones(signal_length, dtype=np.float32)

    got, hr, anchor = k.rpeak_check(np.array(peaks, dtype=np.int64), signal, 400, 3, 30.0, 240.0)

    assert got == code
    if code == k.RPEAK_OK:
        assert hr == pytest.approx(60.0 / (343 / 400))
        assert anchor == 1.0
    else:
        assert np.isnan(hr) and np.isnan(anchor)


def _beat_status(signal, peaks, *, skip_duration_for_boundary=True):
    _, _, _, status = k.beat_spans(
        signal,
        np.array(peaks, dtype=np.int64),
        sampling_rate=100,
        rr_lo=0.3,
        rr_hi=1.2,
        min_amplitude=0.1,
        min_samples=10,
        skip_duration_for_boundary=skip_duration_for_boundary,
    )
    return status.tolist()


def test_beat_spans_reject_each_bad_beat_and_keep_the_others():
    wave = np.sin(np.arange(500) * 0.3)
    even = [50, 150, 250, 350, 450]
    assert _beat_status(wave, even) == [k.BEAT_KEPT] * 5

    with_nan = wave.copy()
    with_nan[260] = np.nan
    assert _beat_status(with_nan, even)[2] == k.BEAT_NAN_OR_INF
    assert _beat_status(with_nan, even).count(k.BEAT_KEPT) == 4

    flat = wave.copy()
    flat[200:300] = 1.0
    assert _beat_status(flat, even) == [0, 0, k.BEAT_FLAT_AMPLITUDE, 0, 0]

    assert _beat_status(wave, [50, 150, 400, 450]) == [
        k.BEAT_KEPT,
        k.BEAT_DURATION_OUT_OF_RANGE,
        k.BEAT_DURATION_OUT_OF_RANGE,
        k.BEAT_KEPT,
    ]
    assert _beat_status(wave, [50, 150, 170, 190, 350]) == [
        0,
        0,
        k.BEAT_DURATION_OUT_OF_RANGE,
        0,
        0,
    ]
    assert _beat_status(wave, [50, 150, 154, 158, 350])[2] == k.BEAT_TOO_FEW_SAMPLES


def test_beat_spans_skip_the_duration_rule_for_a_boundary_beat_only_on_request():
    wave = np.sin(np.arange(500) * 0.3)
    peaks = [50, 150, 250, 350, 380]

    assert _beat_status(wave, peaks)[4] == k.BEAT_KEPT
    assert _beat_status(wave, peaks, skip_duration_for_boundary=False)[4] == (
        k.BEAT_DURATION_OUT_OF_RANGE
    )
