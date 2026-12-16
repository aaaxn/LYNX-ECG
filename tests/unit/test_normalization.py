from __future__ import annotations

import numpy as np
import pytest

from dataset.normalization import (
    DegenerateAmplitudeError,
    normalize_amplitude,
    p95_lead_median_scale,
)

pytestmark = pytest.mark.unit


def _signal(n_leads: int = 3, n_samples: int = 1000) -> np.ndarray:
    return np.random.default_rng(0).standard_normal((n_leads, n_samples)).astype(np.float32)


def test_p95_lead_median_scale_gain_invariance_ratios_and_lead_selection() -> None:
    sig = _signal(3)
    expected = float(
        np.median([np.quantile(np.abs(sig[i].astype(np.float64)), 0.95) for i in range(3)])
    )
    assert p95_lead_median_scale(sig, [0, 1, 2]) == pytest.approx(expected)

    np.testing.assert_allclose(
        normalize_amplitude(sig, [0, 1, 2], method="p95_lead_median"),
        normalize_amplitude((sig * 7.3).astype(np.float32), [0, 1, 2], method="p95_lead_median"),
        rtol=1e-5,
        atol=1e-5,
    )

    scaled = sig.copy()
    scaled[1] *= 3.0
    out = normalize_amplitude(scaled, [0, 1, 2], method="p95_lead_median")
    assert np.quantile(np.abs(out[1]), 0.95) / np.quantile(np.abs(out[0]), 0.95) == pytest.approx(
        np.quantile(np.abs(scaled[1]), 0.95) / np.quantile(np.abs(scaled[0]), 0.95), rel=1e-5
    )

    sig_hi = sig.copy()
    sig_hi[2] *= 1000.0
    exp_01 = float(
        np.median([np.quantile(np.abs(sig[i].astype(np.float64)), 0.95) for i in (0, 1)])
    )
    assert p95_lead_median_scale(sig_hi, [0, 1]) == pytest.approx(exp_01)
    assert p95_lead_median_scale(sig[:2], [0, 1, 5]) == pytest.approx(exp_01)

    one_dead = sig.copy()
    one_dead[0] = 0.0
    assert (p95_lead_median_scale(one_dead, [0, 1, 2]) or 0.0) > 0.0


def test_p95_lead_median_rejects_flat_and_non_finite() -> None:
    with pytest.raises(DegenerateAmplitudeError):
        normalize_amplitude(
            np.zeros((3, 500), dtype=np.float32), [0, 1, 2], method="p95_lead_median"
        )
    with pytest.raises(DegenerateAmplitudeError):
        p95_lead_median_scale(np.full((3, 100), np.nan, dtype=np.float32), [0, 1, 2])
