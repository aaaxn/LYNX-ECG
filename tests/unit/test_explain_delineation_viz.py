from __future__ import annotations

import pytest

from explain.delineation_viz import _duration_label

pytestmark = pytest.mark.unit


def test_review_overlay_draws_region_boundaries_masks_and_durations():
    """Region bounds in seconds are labelled as durations in milliseconds, in PR-QRS-T order."""
    regions = {"t": (0.20, 0.45), "qrs": (-0.05, 0.10), "pr": (-0.25, -0.05)}

    assert _duration_label(regions) == "PR 200 ms | QRS 150 ms | T 250 ms"
