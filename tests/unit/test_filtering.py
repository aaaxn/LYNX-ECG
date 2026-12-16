from __future__ import annotations

import numpy as np
import pytest

from dataset.filtering import apply_bandpass, build_bandpass_sos

pytestmark = pytest.mark.unit


def test_bandpass_passband_zero_phase_lead_independence_and_validation() -> None:
    fs = 400
    t = np.arange(fs * 4) / fs
    in_band = np.sin(2.0 * np.pi * 10.0 * t)
    sig = (in_band + np.sin(2.0 * np.pi * 0.1 * t) + np.sin(2.0 * np.pi * 60.0 * t)).astype(
        np.float32
    )[None, :]
    sos = build_bandpass_sos(sampling_rate=fs, highpass_hz=0.5, lowpass_hz=40.0, order=4)
    out = apply_bandpass(sig, sos=sos)
    assert (
        out.shape == sig.shape
        and out.dtype == np.float32
        and np.percentile(np.abs(out[0]), 99) > 0.8
    )
    freqs = np.fft.rfftfreq(out.shape[1], d=1.0 / fs)
    mag = np.abs(np.fft.rfft(out[0]))
    at = lambda f: mag[int(np.argmin(np.abs(freqs - f)))]  # noqa: E731
    assert at(0.1) < 0.05 * at(10.0) and at(60.0) < 0.05 * at(10.0)

    clean = in_band.astype(np.float32)[None, :]
    clean_out = apply_bandpass(clean, sos=sos)
    assert np.corrcoef(clean[0, fs:-fs], clean_out[0, fs:-fs])[0, 1] > 0.99

    multi = np.stack([in_band, np.sin(2.0 * np.pi * 25.0 * t)]).astype(np.float32)
    np.testing.assert_array_equal(apply_bandpass(multi, sos=sos)[0], clean_out[0])
    with pytest.raises(ValueError, match="NaN/Inf"):
        apply_bandpass(np.full((1, 100), np.nan, dtype=np.float32), sos=sos)
    with pytest.raises(ValueError, match=r"\[n_leads, n_samples\]"):
        apply_bandpass(np.zeros((100,), dtype=np.float32), sos=sos)
