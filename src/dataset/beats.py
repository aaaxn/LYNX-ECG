"""Codes for the position of a beat in its lead."""

from __future__ import annotations


class BoundaryType:
    """Numeric codes of ``graph_boundary_type`` in the HDF5."""

    MIDDLE = 0
    FIRST = 1
    LAST = 2
    ONLY_BEAT = 3
