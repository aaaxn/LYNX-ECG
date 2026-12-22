"""Codes for the position of a beat in its lead."""

from __future__ import annotations


class BoundaryType:
    """Codes of the place of a beat in its recording."""

    MIDDLE = 0
    FIRST = 1
    LAST = 2
    ONLY_BEAT = 3
