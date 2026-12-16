"""Dataclasses bridging compact_nodes_v2 workers to the HDF5 writer."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from dataset.qc import SkipEvent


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
class CompactExamBatch:
    """Packed compact_nodes_v2 arrays for one or more exams."""

    n_exams: int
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


def concat_compact(batches: list[CompactExamBatch]) -> CompactExamBatch:
    if len(batches) == 1:
        return batches[0]
    return CompactExamBatch(
        n_exams=sum(b.n_exams for b in batches),
        exam_scale=np.concatenate([b.exam_scale for b in batches]),
        exam_lead_mask=np.concatenate([b.exam_lead_mask for b in batches]),
        exam_lead_polarity=np.concatenate([b.exam_lead_polarity for b in batches], axis=0),
        exam_n_edges=np.concatenate([b.exam_n_edges for b in batches]),
        beats_per_exam=np.concatenate([b.beats_per_exam for b in batches]),
        graphs_per_exam=np.concatenate([b.graphs_per_exam for b in batches]),
        nodes_per_exam=np.concatenate([b.nodes_per_exam for b in batches]),
        beat_start=np.concatenate([b.beat_start for b in batches]),
        beat_end=np.concatenate([b.beat_end for b in batches]),
        beat_rpeak=np.concatenate([b.beat_rpeak for b in batches]),
        graph_n_nodes=np.concatenate([b.graph_n_nodes for b in batches]),
        node_t_sample=np.concatenate([b.node_t_sample for b in batches]),
        node_y_q=np.concatenate([b.node_y_q for b in batches]),
    )


@dataclass(frozen=True)
class LeadSummary:
    lead: int
    valid: bool
    n_graphs: int
    skips: list[SkipEvent] = field(default_factory=list)
    rpeak_info: dict | None = None


@dataclass(frozen=True)
class ExamResult:
    exam_id: str
    success: bool
    metadata: ExamMetadata | None = None
    leads: list[LeadSummary] = field(default_factory=list)
    compact: CompactExamBatch | None = None
    skips: list[SkipEvent] = field(default_factory=list)
    error: str | None = None

    def all_skips(self) -> list[SkipEvent]:
        events = list(self.skips)
        for ld in self.leads:
            events.extend(ld.skips)
        return events
