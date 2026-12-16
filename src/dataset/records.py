"""Dataclasses bridging the build pipeline (workers) to the HDF5 writer.

The worker→main IPC contract is *packed*: each exam's graphs cross the process
boundary as one :class:`PackedGraphBatch`, the writer's native layout.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from dataset.qc import SkipEvent


@dataclass(frozen=True)
class ExamMetadata:
    """Per-exam metadata that lands in the ``exam_*`` HDF5 table."""

    exam_id: str
    patient_id: str
    strat_fold: int
    labels: np.ndarray
    label_names: tuple[str, ...]
    label_taxonomy: str
    source_sampling_rate: int


@dataclass(frozen=True)
class LeadResult:
    lead: int
    valid: bool
    packed: PackedGraphBatch | None = None
    skips: list[SkipEvent] = field(default_factory=list)
    rpeak_info: dict | None = None


@dataclass(frozen=True)
class PackedGraphBatch:
    """An ordered batch of graphs packed into a few large, typed arrays.

    This is the writer's native layout: per-node / per-edge arrays are
    concatenated in graph order with per-graph counts alongside (CSR-style),
    and per-graph scalar columns live in ``scalars`` keyed by their schema
    dataset name (:data:`dataset.schema.GRAPH_SCALAR_SPECS`). ``edge_index``
    is already validated and narrowed to the storage dtype (int16).
    """

    n_graphs: int
    node_x: np.ndarray
    node_t: np.ndarray
    node_original_sample: np.ndarray
    edge_index: np.ndarray
    node_counts: np.ndarray
    edge_counts: np.ndarray
    scalars: dict[str, np.ndarray]


def concat_packed(packs: list[PackedGraphBatch]) -> PackedGraphBatch:
    if len(packs) == 1:
        return packs[0]
    return PackedGraphBatch(
        n_graphs=sum(p.n_graphs for p in packs),
        node_x=np.concatenate([p.node_x for p in packs], axis=0),
        node_t=np.concatenate([p.node_t for p in packs]),
        node_original_sample=np.concatenate([p.node_original_sample for p in packs]),
        edge_index=np.concatenate([p.edge_index for p in packs], axis=1),
        node_counts=np.concatenate([p.node_counts for p in packs]),
        edge_counts=np.concatenate([p.edge_counts for p in packs]),
        scalars={
            name: np.concatenate([p.scalars[name] for p in packs]) for name in packs[0].scalars
        },
    )


@dataclass(frozen=True)
class CompactExamBatch:
    """Packed compact_nodes_v2 arrays for one or more exams.

    Graphs are stored in ``(exam, lead, beat)`` order, beats in ``(exam, beat)``
    order, and nodes concatenated across graphs with per-graph counts in
    ``graph_n_nodes``. Edges are not stored; ``exam_n_edges`` records each
    exam's exact implied time-space NVG edge count.
    """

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
    """Per-lead stats and skips returned to the main process (no graph data)."""

    lead: int
    valid: bool
    n_graphs: int
    skips: list[SkipEvent] = field(default_factory=list)
    rpeak_info: dict | None = None


@dataclass(frozen=True)
class ExamResult:
    """One exam's worker output (success or recoverable failure).

    ``packed`` carries all of the exam's graphs (valid leads, in
    ``graph_leads`` order, beats in order within each lead); it is ``None``
    when the exam produced no graphs.
    """

    exam_id: str
    success: bool
    metadata: ExamMetadata | None = None
    leads: list[LeadSummary] = field(default_factory=list)
    packed: PackedGraphBatch | None = None
    compact: CompactExamBatch | None = None
    skips: list[SkipEvent] = field(default_factory=list)
    error: str | None = None

    def all_skips(self) -> list[SkipEvent]:
        events = list(self.skips)
        for ld in self.leads:
            events.extend(ld.skips)
        return events
