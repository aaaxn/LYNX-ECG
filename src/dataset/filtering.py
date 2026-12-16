"""Filter design and application for the dataset build pipeline."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy.signal import butter, sosfilt_zi

from dataset.kernels import sosfilt_rows

_ZI_CACHE: dict[bytes, np.ndarray] = {}


def _cached_zi(sos: np.ndarray) -> np.ndarray:
    key = sos.tobytes() + str(sos.shape).encode()
    zi = _ZI_CACHE.get(key)
    if zi is None:
        zi = sosfilt_zi(sos)
        zi.setflags(write=False)
        _ZI_CACHE[key] = zi
    return zi


def sosfiltfilt_padlen(sos: np.ndarray) -> int:
    """Return the exact ``sosfiltfilt`` padding length for second-order sections ``sos``."""
    sos_arr = np.asarray(sos, dtype=np.float64)
    ntaps = 2 * sos_arr.shape[0] + 1
    ntaps -= int(min((sos_arr[:, 2] == 0).sum(), (sos_arr[:, 5] == 0).sum()))
    return int(ntaps * 3)


def sosfiltfilt_rows(sos: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Zero-phase SOS filter of each row of a 2-D ``x``; returns float64."""
    sos = np.asarray(sos, dtype=np.float64)
    edge = sosfiltfilt_padlen(sos)
    if x.shape[1] <= edge:
        raise ValueError(
            f"The length of the input vector x must be greater than padlen, which is {edge}."
        )
    ext = np.concatenate(
        (
            2 * x[:, 0:1] - x[:, edge:0:-1],
            x,
            2 * x[:, -1:] - x[:, -2 : -(edge + 2) : -1],
        ),
        axis=1,
    )
    zi = _cached_zi(sos)
    y = np.array(ext, dtype=np.float64, order="C")
    state = np.ascontiguousarray((zi[:, None, :] * ext[:, :1][None, :, :]).transpose(1, 0, 2))
    sosfilt_rows(sos, y, state)
    y = np.ascontiguousarray(y[:, ::-1])
    state = np.ascontiguousarray((zi[:, None, :] * y[:, :1][None, :, :]).transpose(1, 0, 2))
    sosfilt_rows(sos, y, state)
    return y[:, ::-1][:, edge:-edge]


def build_bandpass_sos(
    *,
    sampling_rate: int,
    highpass_hz: float,
    lowpass_hz: float,
    order: int,
) -> np.ndarray:
    """Design a zero-phase Butterworth band-pass as second-order sections."""
    fs = float(sampling_rate)
    if fs <= 0:
        raise ValueError(f"sampling_rate must be positive, got {sampling_rate}")
    if not (0.0 < float(highpass_hz) < float(lowpass_hz) < fs / 2.0):
        raise ValueError(
            "band-pass requires 0 < highpass_hz < lowpass_hz < Nyquist (fs/2); "
            f"got highpass_hz={highpass_hz}, lowpass_hz={lowpass_hz}, fs={fs}"
        )
    if int(order) <= 0:
        raise ValueError(f"order must be positive, got {order}")
    return butter(
        int(order),
        [float(highpass_hz), float(lowpass_hz)],
        btype="bandpass",
        fs=fs,
        output="sos",
    )


@lru_cache(maxsize=64)
def _bandpass_sos_master(
    *, sampling_rate: int, highpass_hz: float, lowpass_hz: float, order: int
) -> np.ndarray:
    sos = build_bandpass_sos(
        sampling_rate=sampling_rate,
        highpass_hz=highpass_hz,
        lowpass_hz=lowpass_hz,
        order=order,
    )
    sos.setflags(write=False)
    return sos


def cached_bandpass_sos(
    *, sampling_rate: int, highpass_hz: float, lowpass_hz: float, order: int
) -> np.ndarray:
    """Memoized :func:`build_bandpass_sos`; returns a fresh writable copy."""
    return _bandpass_sos_master(
        sampling_rate=sampling_rate,
        highpass_hz=highpass_hz,
        lowpass_hz=lowpass_hz,
        order=order,
    ).copy()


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
