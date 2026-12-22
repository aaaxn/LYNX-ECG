"""Filter design and zero-phase SOS application for the dataset build pipeline."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy.signal import butter, sosfilt_zi

from lynx_ecg.data.kernels import sosfilt_rows

_ZI_CACHE: dict[bytes, np.ndarray] = {}


def sosfiltfilt_padlen(sos: np.ndarray) -> int:
    """Return the exact ``sosfiltfilt`` padding length for second-order sections ``sos``."""
    arr = np.asarray(sos, dtype=np.float64)
    ntaps = 2 * arr.shape[0] + 1 - int(min((arr[:, 2] == 0).sum(), (arr[:, 5] == 0).sum()))
    return int(ntaps * 3)


def sosfiltfilt_rows(sos: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Zero-phase SOS filter of each row of a 2-D ``x``; returns float64."""
    sos = np.asarray(sos, dtype=np.float64)
    edge = sosfiltfilt_padlen(sos)
    if x.shape[1] <= edge:
        raise ValueError(f"signal length {x.shape[1]} must exceed padlen {edge}")
    ext = np.concatenate(
        (2 * x[:, 0:1] - x[:, edge:0:-1], x, 2 * x[:, -1:] - x[:, -2 : -(edge + 2) : -1]), axis=1
    )
    if (zi := _ZI_CACHE.get(key := sos.tobytes())) is None:
        zi = _ZI_CACHE.setdefault(key, sosfilt_zi(sos))
    y = np.array(ext, dtype=np.float64, order="C")
    for _ in range(2):
        state = np.ascontiguousarray((zi[:, None, :] * y[:, :1][None, :, :]).transpose(1, 0, 2))
        sosfilt_rows(sos, y, state)
        y = np.ascontiguousarray(y[:, ::-1])
    return y[:, edge:-edge]


def build_bandpass_sos(
    *, sampling_rate: int, highpass_hz: float, lowpass_hz: float, order: int
) -> np.ndarray:
    """Design a Butterworth band-pass as second-order sections."""
    fs = float(sampling_rate)
    if fs <= 0 or not (0.0 < highpass_hz < lowpass_hz < fs / 2.0) or order <= 0:
        raise ValueError(
            f"invalid bandpass ({highpass_hz}, {lowpass_hz}) Hz order {order} for fs={fs}"
        )
    return butter(order, [highpass_hz, lowpass_hz], btype="bandpass", fs=fs, output="sos")


@lru_cache(maxsize=64)
def cached_bandpass_sos(
    *, sampling_rate: int, highpass_hz: float, lowpass_hz: float, order: int
) -> np.ndarray:
    sos = build_bandpass_sos(
        sampling_rate=sampling_rate, highpass_hz=highpass_hz, lowpass_hz=lowpass_hz, order=order
    )
    sos.setflags(write=False)
    return sos


def apply_bandpass(signal: np.ndarray, *, sos: np.ndarray) -> np.ndarray:
    """Zero-phase band-pass a ``[n_leads, n_samples]`` signal along the sample axis."""
    sig = np.asarray(signal, dtype=np.float32)
    if sig.ndim != 2:
        raise ValueError(f"signal must be [n_leads, n_samples], got shape {sig.shape}")
    if not np.isfinite(sig).all():
        raise ValueError("signal contains NaN/Inf before filtering")
    filtered = np.asarray(sosfiltfilt_rows(sos, sig.astype(np.float64)), dtype=np.float32)
    if not np.isfinite(filtered).all():
        raise ValueError("signal contains NaN/Inf after filtering")
    return filtered
