from __future__ import annotations

import pytest

from dataset.qc import SkipEvent

pytestmark = pytest.mark.unit


def test_skip_event_to_dict_minimal():
    e = SkipEvent(level="exam", reason="exam_no_valid_leads")
    d = e.to_dict()
    assert d == {"level": "exam", "reason": "exam_no_valid_leads", "details": {}}


def test_skip_event_to_dict_full():
    e = SkipEvent(
        level="beat",
        reason="beat_flat_amplitude",
        exam_id="12345",
        lead=1,
        beat_index=7,
        details={"amplitude_range": 0.00003, "beat_min_amplitude": 0.0001},
    )
    d = e.to_dict()
    assert d["level"] == "beat"
    assert d["exam_id"] == "12345"
    assert d["lead"] == 1
    assert d["beat_index"] == 7
    assert d["details"]["amplitude_range"] == 0.00003
