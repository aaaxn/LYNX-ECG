"""Per-class positive-class weighting for ``nn.BCEWithLogitsLoss``.

The single public entry-point is :func:`compute_pos_weight`. It accepts
TRAIN-split positive counts and returns a per-class ``pos_weight`` vector
(or ``None`` to disable weighting).

Policies (string keys, all derived from TRAIN counts only):

- ``"none"``     -> ``None``; downstream uses the unweighted BCE loss.
- ``"inv_freq"`` -> per-class ``neg / pos``; matches the standard
  ``BCEWithLogitsLoss`` ``pos_weight`` definition for class-imbalanced
  multi-label problems.
- ``"sqrt_inv_freq"`` -> ``sqrt(neg / pos)``; the milder square-root variant
  that scales positive gradients without overwhelming the optimizer when
  the rarest classes have very small ``pos`` counts.

An explicit list of per-class weights is also accepted; its length must
match the number of classes, every entry must be strictly positive and
finite (NaN / inf are rejected loudly).

Returned arrays are ``float64`` for deterministic numerical computation; the
training CLI is responsible for casting to the training dtype and moving the
tensor to the model device.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import numpy as np

PosWeightPolicy = Literal["none", "inv_freq", "sqrt_inv_freq"]


def compute_pos_weight(
    pos_counts: Sequence[int] | np.ndarray,
    total: int,
    policy: PosWeightPolicy | Sequence[float],
) -> np.ndarray | None:
    """Return the per-class ``pos_weight`` vector for the requested policy.

    ``None`` means "no weighting"; callers wire that to a plain
    ``nn.BCEWithLogitsLoss()`` with no ``pos_weight`` argument. Any other
    return value is a ``[C]`` ``float64`` array safe to pass directly to
    ``nn.BCEWithLogitsLoss(pos_weight=...)`` (after ``torch.from_numpy``).

    Validation is intentionally strict: silent zero / NaN / inf weights
    would distort every gradient for the whole run.
    """
    pos = np.asarray(pos_counts, dtype=np.int64)
    if pos.ndim != 1:
        raise ValueError(f"pos_counts must be 1-D, got shape {pos.shape}")
    n_classes = int(pos.shape[0])
    total_int = int(total)
    if total_int <= 0:
        raise ValueError(f"total must be > 0, got {total_int}")
    if (pos < 0).any():
        raise ValueError(f"pos_counts must be non-negative, got {pos.tolist()}")
    if (pos > total_int).any():
        raise ValueError(
            f"per-class pos_counts must each be <= total ({total_int}), got {pos.tolist()}"
        )
    if isinstance(policy, str):
        if policy == "none":
            return None
        if policy not in ("inv_freq", "sqrt_inv_freq"):
            raise ValueError(f"unknown pos_weight policy {policy!r}")
        zero_pos = np.where(pos == 0)[0].tolist()
        zero_neg = np.where(pos == total_int)[0].tolist()
        if zero_pos or zero_neg:
            raise ValueError(
                f"policy {policy!r} requires every class to have both "
                f"positives and negatives in train; "
                f"zero-positive classes={zero_pos}, "
                f"zero-negative classes={zero_neg}"
            )
        ratio = (total_int - pos).astype(np.float64) / pos.astype(np.float64)
        if policy == "inv_freq":
            return ratio
        return np.sqrt(ratio)
    arr = np.asarray(policy, dtype=np.float64)
    if arr.shape != (n_classes,):
        raise ValueError(
            f"explicit pos_weight list must have length {n_classes}, got shape {arr.shape}"
        )
    if not np.isfinite(arr).all():
        raise ValueError(
            f"explicit pos_weight values must be finite (no NaN / inf), got {arr.tolist()}"
        )
    if (arr <= 0).any():
        raise ValueError(
            f"explicit pos_weight values must be strictly positive, got {arr.tolist()}"
        )
    return arr
