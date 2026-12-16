"""Quality-control rules and the ``SkipEvent`` data class.

Pure functions with no I/O and no logging. Each ``validate_*`` function returns
either ``None`` (the input passes QC) or a string identifying the failure
reason. Reasons match the canonical names used in ``reports/<base>/skipped.jsonl``
and ``report.json["skip_breakdown"]``.

Reason vocabulary:

R-peak / lead level:
- ``rpeak_detection_exception``
- ``rpeak_no_valid_polarity``
- ``rpeak_too_few_peaks``
- ``rpeak_non_monotonic``
- ``rpeak_out_of_bounds``
- ``rpeak_hr_out_of_range``
- ``too_few_valid_beats``
- ``lead_index_out_of_bounds``
- ``signal_too_short_for_filter``

Beat level:
- ``beat_nan_or_inf``
- ``beat_duration_out_of_range``
- ``beat_too_few_samples``
- ``beat_flat_amplitude``
- ``beat_anchor_out_of_bounds``
- ``pip_invalid_output``

Exam level:
- ``amplitude_norm_zero_scale``
- ``exam_no_valid_leads``
- ``exam_unexpected_error``
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class SkipEvent:
    """A single recoverable failure / drop event (logged to skipped.jsonl)."""

    level: str
    reason: str
    details: dict[str, Any] = field(default_factory=dict)
    exam_id: str | None = None
    lead: int | None = None
    beat_index: int | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"level": self.level, "reason": self.reason}
        if self.exam_id is not None:
            out["exam_id"] = self.exam_id
        if self.lead is not None:
            out["lead"] = int(self.lead)
        if self.beat_index is not None:
            out["beat_index"] = int(self.beat_index)
        out["details"] = dict(self.details)
        return out


@dataclass(frozen=True)
class QcContract:
    """The output contract a node reducer promises for a single beat.

    ``expected_count`` is the exact number of selected nodes required, already
    resolved against the beat length (``None`` for variable-size reducers such
    as turning_points, which impose no exact count).
    """

    expected_count: int | None
