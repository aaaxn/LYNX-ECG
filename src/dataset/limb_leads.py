"""Einthoven and Goldberger identities of the 12-lead ECG.

Three limb electrodes give the six limb leads, so DIII, AVR, AVL and AVF are
fixed linear functions of DI and DII::

    DIII = DII - DI          (Einthoven)
    AVR  = -(DI + DII) / 2   (Goldberger)
    AVL  = DI - DII / 2
    AVF  = DII - DI / 2

A source that stores the limb leads in another order breaks these identities
in every exam, but the graphs built from it look plausible. The check here
makes such a source fail where its signals enter the build.

The residual of one exam is the largest of ``||x_k - f_k(DI, DII)|| / ||x_k||``
over the four derived leads. Real files score a median of 0.006 (PTB-XL) to
0.03 (CODE-Test) and a wrong limb order scores a median of 2 or more. Some real
exams fail the identities in the right order (36 of the 827 CODE-Test exams),
so the rule is on the median exam: the lead order belongs to the file, not to
one exam.

Sources that store only DI and DII (the CODE-100 WFDB records) derive the
other limb leads from them, so the check passes and says nothing about them.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

LIMB_LEAD_RESIDUAL_MAX = 0.2


class LeadOrderError(ValueError):
    """The limb leads of a source do not follow DI, DII, DIII, AVR, AVL, AVF."""


def limb_lead_residual(signal: np.ndarray) -> float:
    """Return the identity residual of one exam, ``[n_leads, n_samples]`` in canonical order.

    A derived lead that is zero where its formula is also zero scores 0, so
    zero padding and all-zero exams pass.
    """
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
    """Raise ``LeadOrderError`` when the median exam breaks the limb-lead identities.

    ``signals`` holds one ``[n_leads, n_samples]`` array per exam, in the
    canonical order DI, DII, DIII, AVR, AVL, AVF, V1..V6. An exam with
    non-finite samples has no residual; the signal QC of the build owns it.
    """
    check_limb_lead_residuals(
        np.array([limb_lead_residual(signal) for signal in signals]), context=context
    )


def check_limb_lead_residuals(residuals: np.ndarray, *, context: str) -> None:
    """Raise ``LeadOrderError`` when the median of the exam residuals is too large.

    NaN residuals (exams with non-finite samples) are left out.
    """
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
