from __future__ import annotations

import numpy as np
import pytest


def _simulate(
    duration: float = 10.0,
    sampling_rate: int = 400,
    heart_rate: int = 70,
    noise: float = 0.0,
    seed: int = 42,
) -> np.ndarray:
    import neurokit2 as nk

    sig = nk.ecg_simulate(
        duration=duration,
        sampling_rate=sampling_rate,
        heart_rate=heart_rate,
        noise=noise,
        random_state=seed,
    )
    return np.asarray(sig, dtype=np.float32)


def _read_only(array: np.ndarray) -> np.ndarray:
    array.setflags(write=False)
    return array


@pytest.fixture(scope="session")
def synthetic_ecg_clean() -> np.ndarray:
    return _read_only(_simulate(duration=10.0, sampling_rate=400, heart_rate=70, noise=0.0))


@pytest.fixture(scope="session")
def synthetic_ecg_inverted(synthetic_ecg_clean: np.ndarray) -> np.ndarray:
    return _read_only(np.negative(synthetic_ecg_clean))


@pytest.fixture(scope="session")
def synthetic_ecg_noisy() -> np.ndarray:
    return _read_only(_simulate(duration=10.0, sampling_rate=400, heart_rate=70, noise=0.1))


@pytest.fixture(scope="session")
def synthetic_ecg_flat() -> np.ndarray:
    return _read_only(np.zeros(4000, dtype=np.float32))


@pytest.fixture(scope="session")
def synthetic_ecg_500hz() -> np.ndarray:
    return _read_only(_simulate(duration=10.0, sampling_rate=500, heart_rate=70, noise=0.0))


@pytest.fixture(scope="session")
def synthetic_ecg_fast_hr() -> np.ndarray:
    return _read_only(_simulate(duration=10.0, sampling_rate=400, heart_rate=150, noise=0.0))
