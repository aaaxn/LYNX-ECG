"""Anti-aliased signal resampling."""

from __future__ import annotations

from math import gcd

import numpy as np
from scipy.signal import resample_poly


def resample_signal(signal: np.ndarray, orig_hz: int, target_hz: int) -> np.ndarray:
    """Resample a ``[n_leads, n_samples]`` signal from ``orig_hz`` to ``target_hz``."""
    if orig_hz <= 0 or target_hz <= 0:
        raise ValueError(f"sampling rates must be positive, got {orig_hz} -> {target_hz}")
    sig = np.asarray(signal, dtype=np.float32)
    if sig.ndim != 2:
        raise ValueError(f"signal must be [n_leads, n_samples], got {sig.shape}")
    if orig_hz == target_hz:
        return sig
    g = gcd(int(orig_hz), int(target_hz))
    return resample_poly(sig, up=int(target_hz) // g, down=int(orig_hz) // g, axis=1).astype(
        np.float32, copy=False
    )
