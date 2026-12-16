"""Quality-control rules and the ``SkipEvent`` data class."""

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
