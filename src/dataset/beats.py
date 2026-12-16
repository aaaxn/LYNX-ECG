"""Codes for the position of a beat in its lead.

``dataset.kernels.beat_spans`` cuts a lead into beats at the midpoints between
adjacent R-peaks. The first beat starts at sample 0, and the last beat ends at
the final sample of the signal. Both have a non-zero ``boundary_type``.

``boundary_type`` codes (int8):

- ``0``: middle beat
- ``1``: first beat (boundary at signal start)
- ``2``: last beat (boundary at signal end)
- ``3``: only beat (single R-peak)
"""

from __future__ import annotations


class BoundaryType:
    """Numeric codes of ``graph_boundary_type`` in the HDF5."""

    MIDDLE = 0
    FIRST = 1
    LAST = 2
    ONLY_BEAT = 3
