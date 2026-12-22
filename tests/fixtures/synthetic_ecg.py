from __future__ import annotations

import numpy as np
import pytest


def synthetic_ecg(
    *, n_leads: int = 12, fs: int = 300, hr_bpm: float = 72.0, seed: int = 0
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = round(fs * 10.0)
    t = np.arange(n, dtype=np.float64) / fs
    base = np.zeros(n, dtype=np.float64)
    for rt in np.arange(0.5, 9.7, 60.0 / hr_bpm):
        for amp, dt, sd in (
            (0.15, -0.16, 0.025),
            (-0.15, -0.025, 0.008),
            (1.20, 0.0, 0.012),
            (-0.30, 0.025, 0.010),
            (0.30, 0.24, 0.045),
        ):
            base += amp * np.exp(-0.5 * ((t - (rt + dt)) / sd) ** 2)
    scales, signs = np.linspace(0.6, 1.4, n_leads), np.ones(n_leads)
    if n_leads >= 7:
        signs[3] = signs[6] = -1.0
    noise = rng.normal(0.0, 0.005, (n_leads, n))
    return (signs[:, None] * scales[:, None] * base[None, :] + noise).astype(np.float32)


def _simulate(sampling_rate: int = 400) -> np.ndarray:
    import neurokit2 as nk

    sig = nk.ecg_simulate(
        duration=10.0, sampling_rate=sampling_rate, heart_rate=70, random_state=42
    )
    arr = np.asarray(sig, dtype=np.float32)
    arr.setflags(write=False)
    return arr


@pytest.fixture(scope="session")
def synthetic_ecg_clean() -> np.ndarray:
    return _simulate(400)


@pytest.fixture(scope="session")
def synthetic_ecg_inverted(synthetic_ecg_clean: np.ndarray) -> np.ndarray:
    arr = np.negative(synthetic_ecg_clean)
    arr.setflags(write=False)
    return arr


@pytest.fixture(scope="session")
def synthetic_ecg_flat() -> np.ndarray:
    arr = np.zeros(4000, dtype=np.float32)
    arr.setflags(write=False)
    return arr


@pytest.fixture(scope="session")
def synthetic_ecg_500hz() -> np.ndarray:
    return _simulate(500)
