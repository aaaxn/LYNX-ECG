"""Dataclasses bridging dataset build workers to the HDF5 writer."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from typing import Any

import numpy as np


@dataclass(frozen=True)
class SkipEvent:
    """A single recoverable drop event logged to ``skipped.jsonl``."""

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
class ExamMetadata:
    exam_id: str
    patient_id: str
    strat_fold: int
    labels: np.ndarray
    label_names: tuple[str, ...]
    label_taxonomy: str
    source_sampling_rate: int


@dataclass(frozen=True)
class GraphExamBatch:
    """Packed arrays for one or more processed exams."""

    exam_scale: np.ndarray
    exam_lead_mask: np.ndarray
    exam_lead_polarity: np.ndarray
    exam_n_edges: np.ndarray
    beats_per_exam: np.ndarray
    graphs_per_exam: np.ndarray
    nodes_per_exam: np.ndarray
    beat_start: np.ndarray
    beat_end: np.ndarray
    beat_rpeak: np.ndarray
    graph_n_nodes: np.ndarray
    node_t_sample: np.ndarray
    node_y_q: np.ndarray


def concat_exam_batches(batches: list[GraphExamBatch]) -> GraphExamBatch:
    if len(batches) == 1:
        return batches[0]
    return GraphExamBatch(
        **{
            f.name: np.concatenate([getattr(b, f.name) for b in batches], axis=0)
            for f in fields(GraphExamBatch)
        }
    )


@dataclass(frozen=True)
class ExamResult:
    exam_id: str
    success: bool
    metadata: ExamMetadata | None = None
    batch: GraphExamBatch | None = None
    skips: list[SkipEvent] = field(default_factory=list)
    n_leads_seen: int = 0
    n_leads_kept: int = 0
    n_beats_kept: int = 0
    error: str | None = None
