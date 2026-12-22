from __future__ import annotations

import numpy as np
import pytest
from scipy.signal import sosfiltfilt

from lynx_ecg.data.filtering import apply_bandpass, build_bandpass_sos, sosfiltfilt_rows
from lynx_ecg.data.normalization import DegenerateAmplitudeError, p95_lead_median_scale

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_sosfiltfilt_rows_is_bitwise_scipy(dtype) -> None:
    rng = np.random.default_rng(0)
    for fs, n in ((300, 3000), (400, 4096), (500, 5000), (300, 40)):
        sos = build_bandpass_sos(sampling_rate=fs, highpass_hz=0.5, lowpass_hz=40.0, order=4)
        x = (rng.standard_normal((12, n)) * rng.uniform(0.01, 5.0)).astype(dtype)
        exp, got = np.ascontiguousarray(sosfiltfilt(sos, x, axis=1)), sosfiltfilt_rows(sos, x)
        assert got.dtype == exp.dtype
        np.testing.assert_array_equal(
            got.view(f"u{got.dtype.itemsize}"), exp.view(f"u{exp.dtype.itemsize}")
        )


def test_bandpass_passband_and_validation() -> None:
    fs, t = 400, np.arange(1600) / 400.0
    in_band = np.sin(2.0 * np.pi * 10.0 * t)
    sig = (in_band + np.sin(2.0 * np.pi * 0.1 * t) + np.sin(2.0 * np.pi * 60.0 * t)).astype(
        np.float32
    )[None, :]
    sos = build_bandpass_sos(sampling_rate=fs, highpass_hz=0.5, lowpass_hz=40.0, order=4)
    out = apply_bandpass(sig, sos=sos)
    freqs, mag = np.fft.rfftfreq(out.shape[1], d=1.0 / fs), np.abs(np.fft.rfft(out[0]))
    peak = [mag[int(np.argmin(np.abs(freqs - f)))] for f in (0.1, 10.0, 60.0)]
    assert out.dtype == np.float32 and peak[0] < 0.05 * peak[1] and peak[2] < 0.05 * peak[1]
    clean = apply_bandpass(in_band.astype(np.float32)[None, :], sos=sos)
    assert np.corrcoef(in_band[fs:-fs], clean[0, fs:-fs])[0, 1] > 0.99
    with pytest.raises(ValueError, match="NaN/Inf"):
        apply_bandpass(np.full((1, 100), np.nan, np.float32), sos=sos)
    with pytest.raises(ValueError, match=r"\[n_leads, n_samples\]"):
        apply_bandpass(np.zeros((100,), np.float32), sos=sos)


def test_p95_lead_median_scale_invariance_and_rejection() -> None:
    sig = np.random.default_rng(0).standard_normal((3, 1000)).astype(np.float32)
    scale = p95_lead_median_scale(sig, [0, 1, 2])
    assert scale == pytest.approx(
        float(np.median(np.quantile(np.abs(sig.astype(np.float64)), 0.95, axis=1)))
    )
    assert p95_lead_median_scale((sig * 7.3).astype(np.float32), [0, 1, 2]) == pytest.approx(
        scale * 7.3, rel=1e-5
    )
    sig_hi = sig.copy()
    sig_hi[2] *= 1000.0
    assert p95_lead_median_scale(sig_hi, [0, 1]) == pytest.approx(
        p95_lead_median_scale(sig[:2], [0, 1, 5])
    )
    for bad in (np.zeros((3, 100), np.float32), np.full((3, 100), np.nan, np.float32)):
        with pytest.raises(DegenerateAmplitudeError):
            p95_lead_median_scale(bad, [0, 1, 2])
