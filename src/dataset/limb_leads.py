"""Einthoven and Goldberger identities of the 12-lead ECG."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

LIMB_LEAD_RESIDUAL_MAX = 0.2


class LeadOrderError(ValueError):
    """The limb leads of a source do not follow DI, DII, DIII, AVR, AVL, AVF."""


def limb_lead_residual(signal: np.ndarray) -> float:
    """Return the identity residual of one exam, ``[n_leads, n_samples]`` in canonical order."""
    x = np.asarray(signal, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] < 6:
        raise LeadOrderError(f"expected a 2-D signal with 6 or more leads, got shape {x.shape}")
    di, dii = x[0], x[1]
    expected = np.stack([dii - di, -(di + dii) / 2, di - dii / 2, dii - di / 2])
    error = np.linalg.norm(x[2:6] - expected, axis=1)
    norm = np.linalg.norm(x[2:6], axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        relative = np.where(error == 0, 0.0, error / norm)
    return float(relative.max())


def require_limb_lead_identities(signals: Iterable[np.ndarray], *, context: str) -> None:
    """Raise ``LeadOrderError`` when the median exam breaks the limb-lead identities."""
    check_limb_lead_residuals(
        np.array([limb_lead_residual(signal) for signal in signals]), context=context
    )


def check_limb_lead_residuals(residuals: np.ndarray, *, context: str) -> None:
    """Raise ``LeadOrderError`` when the median of the exam residuals is too large."""
    residuals = residuals[~np.isnan(residuals)]
    if residuals.size == 0:
        raise LeadOrderError(f"{context}: no exams with finite signals to check")
    median = float(np.median(residuals))
    if not median <= LIMB_LEAD_RESIDUAL_MAX:
        raise LeadOrderError(
            f"{context}: median limb-lead identity residual {median:.3f} over "
            f"{residuals.size} exams exceeds {LIMB_LEAD_RESIDUAL_MAX}. The limb leads "
            "are not in the order DI, DII, DIII, AVR, AVL, AVF."
        )
