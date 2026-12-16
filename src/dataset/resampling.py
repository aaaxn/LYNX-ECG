"""Anti-aliased signal resampling."""

from __future__ import annotations

from math import gcd

import numpy as np
from scipy.signal import resample_poly


def resample_signal(signal: np.ndarray, orig_hz: int, target_hz: int) -> np.ndarray:
    """Resample a ``[n_leads, n_samples]`` signal from ``orig_hz`` to ``target_hz``."""
    if orig_hz <= 0 or target_hz <= 0:
        raise ValueError(f"sampling rates must be positive, got orig={orig_hz}, target={target_hz}")
    sig = np.asarray(signal, dtype=np.float32)
    if sig.ndim != 2:
        raise ValueError(f"signal must be 2-D [n_leads, n_samples], got shape {sig.shape}")
    if orig_hz == target_hz:
        return sig
    divisor = gcd(int(orig_hz), int(target_hz))
    up = int(target_hz) // divisor
    down = int(orig_hz) // divisor
    resampled = resample_poly(sig, up=up, down=down, axis=1)
    return resampled.astype(np.float32, copy=False)
