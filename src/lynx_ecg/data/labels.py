"""Validation helpers for label definitions and binary label arrays."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def validate_label_definition(
    label_names: Sequence[object], label_taxonomy: object, *, context: str
) -> tuple[tuple[str, ...], str]:
    """Validate non-empty unique string label names and a non-empty taxonomy string."""
    if isinstance(label_names, (str, bytes)):
        raise ValueError(f"{context}: label names must be a sequence of strings")
    names = tuple(label_names)
    if not names or not all(isinstance(n, str) and n != "" for n in names):
        raise ValueError(f"{context}: label names must be non-empty strings")
    if len(set(names)) != len(names):
        raise ValueError(f"{context}: label names must be unique")
    if not isinstance(label_taxonomy, str) or not label_taxonomy:
        raise ValueError(f"{context}: label taxonomy must be a non-empty string")
    return tuple(str(n) for n in names), label_taxonomy


def validate_labels(values: object, *, shape: tuple[int, ...], context: str) -> np.ndarray:
    """Validate a binary 0/1 numeric label array of ``shape`` and return ``uint8``."""
    raw = np.asarray(values)
    if raw.shape != shape:
        raise ValueError(f"{context}: label shape {raw.shape} != expected {shape}")
    if raw.dtype.kind not in "buif":
        raise ValueError(f"{context}: labels must be numeric")
    if not np.isfinite(raw).all():
        raise ValueError(f"{context}: labels must be finite")
    if not ((raw == 0) | (raw == 1)).all():
        raise ValueError(f"{context}: labels must be binary 0 or 1")
    return raw.astype(np.uint8, copy=False)
