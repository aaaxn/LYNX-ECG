"""Einthoven and Goldberger identities of the 12-lead ECG."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

LIMB_LEAD_RESIDUAL_MAX = 0.2


class LeadOrderError(ValueError):
    """The limb leads of a source do not follow DI, DII, DIII, AVR, AVL, AVF."""


def limb_lead_residual(signal: np.ndarray) -> float:
    """Return the identity residual of one ``[n_leads, n_samples]`` exam."""
    x = np.asarray(signal, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] < 6:
        raise LeadOrderError(f"expected 2-D signal with >= 6 leads, got {x.shape}")
    di, dii = x[0], x[1]
    expected = np.stack([dii - di, -(di + dii) / 2, di - dii / 2, dii - di / 2])
    error = np.linalg.norm(x[2:6] - expected, axis=1)
    norm = np.linalg.norm(x[2:6], axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return float(np.where(error == 0, 0.0, error / norm).max())


def check_limb_lead_order(signals: Iterable[np.ndarray], *, context: str) -> None:
    """Raise ``LeadOrderError`` when the median exam breaks the limb-lead identities."""
    check_limb_lead_residuals(np.array([limb_lead_residual(s) for s in signals]), context=context)


def check_limb_lead_residuals(residuals: np.ndarray, *, context: str) -> None:
    """Raise ``LeadOrderError`` when the median residual exceeds ``LIMB_LEAD_RESIDUAL_MAX``."""
    finite = residuals[~np.isnan(residuals)]
    if finite.size == 0:
        raise LeadOrderError(f"{context}: no exams with finite signals to check")
    median = float(np.median(finite))
    if not median <= LIMB_LEAD_RESIDUAL_MAX:
        raise LeadOrderError(
            f"{context}: median limb-lead residual {median:.3f} over {finite.size} exams "
            f"exceeds {LIMB_LEAD_RESIDUAL_MAX} (expected DI, DII, DIII, AVR, AVL, AVF)"
        )
