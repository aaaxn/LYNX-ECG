"""An exam as an editable timeline of beat graphs, and its model inputs.

A timing intervention edits the timeline (beat order, beat copies, node times)
and :func:`to_data` derives every time input from it with the rules of the
dataset build and the loader: ``t_norm_beat`` with
:func:`dataset.kernels.fill_node_features`, the edge attributes with
:func:`dataset.edge_attrs.compute_edge_attrs`, and ``node_rpeak_t``,
``beat_feat`` and ``beat_rpeak_t`` with :func:`training.beat_timing.beat_timing`.
Positions are in samples of the stored rate and may be fractional after an edit.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, replace

import h5py
import numpy as np
import torch
from torch_geometric.data import Batch

from dataset.edge_attrs import compute_edge_attrs
from dataset.graph_ops import build_visibility_graph
from dataset.kernels import FEATURE_AMPLITUDE, FEATURE_T_NORM_BEAT, fill_node_features
from training.beat_timing import beat_timing
from training.dataset import HierData, _build_super_edges
from training.inference import batch_to_forward_kwargs

FEATURE_CODES = {"amplitude": FEATURE_AMPLITUDE, "t_norm_beat": FEATURE_T_NORM_BEAT}


@dataclass(frozen=True)
class Beat:
    """One beat graph. ``start``, ``end`` and ``r_peak`` are exam samples, ``node_pos``
    are samples from ``start``, and ``edge_index`` is local to the beat."""

    lead: int
    index: int
    start: float
    end: float
    r_peak: float
    boundary: int
    polarity: int
    node_pos: np.ndarray
    amp: np.ndarray
    edge_index: np.ndarray

    @property
    def span(self) -> float:
        return self.end - self.start

    @property
    def r_local(self) -> float:
        return self.r_peak - self.start


@dataclass(frozen=True)
class ExamTimeline:
    """The beat graphs of one exam in (lead, beat) order."""

    beats: tuple[Beat, ...]
    fs: float
    max_gap_samples: int | None
    node_features: tuple[str, ...]
    edge_attr_names: tuple[str, ...]
    labels: np.ndarray

    def with_beats(self, beats: Sequence[Beat]) -> ExamTimeline:
        return replace(self, beats=tuple(beats))


class TimelineSource:
    """Reads exam timelines from a graph HDF5."""

    def __init__(self, h5: h5py.File) -> None:
        self.h5 = h5
        self.fs = float(h5.attrs["sampling_rate"])
        reduction = json.loads(h5.attrs["config_json"])["node_reduction"]
        max_gap_ms = (reduction.get("turning_points") or {}).get("max_gap_ms")
        self.max_gap_samples = (
            None if max_gap_ms is None else max(1, round(max_gap_ms * self.fs / 1000.0))
        )
        self.node_features = tuple(str(n) for n in h5.attrs["node_feature_names"])
        self.edge_attr_names = tuple(str(n) for n in h5.attrs["edge_attr_names"])
        graph_exam = np.asarray(h5["graph_exam_index"][:], dtype=np.int64)
        exams = np.arange(h5["exam_labels"].shape[0])
        self.graph_start = np.searchsorted(graph_exam, exams, side="left")
        self.graph_end = np.searchsorted(graph_exam, exams, side="right")
        self.fields = {
            name: np.asarray(h5[name][:])
            for name in (
                "graph_lead",
                "graph_beat_index",
                "graph_start_sample",
                "graph_end_sample",
                "graph_r_peak_sample",
                "graph_boundary_type",
                "graph_rpeak_polarity",
                "graph_node_ptr",
                "graph_edge_ptr",
            )
        }
        self.labels = np.asarray(h5["exam_labels"][:])

    def __len__(self) -> int:
        return int(self.labels.shape[0])

    def exam(self, exam_idx: int) -> ExamTimeline:
        f = self.fields
        g0, g1 = int(self.graph_start[exam_idx]), int(self.graph_end[exam_idx])
        n0, n1 = int(f["graph_node_ptr"][g0]), int(f["graph_node_ptr"][g1])
        e0, e1 = int(f["graph_edge_ptr"][g0]), int(f["graph_edge_ptr"][g1])
        original = np.asarray(self.h5["node_original_sample"][n0:n1], dtype=np.int64)
        node_x = np.asarray(self.h5["node_x"][n0:n1])
        edges = np.asarray(self.h5["edge_index"][:, e0:e1], dtype=np.int64)
        amp_col = self.node_features.index("amplitude")
        beats = []
        for g in range(g0, g1):
            a, b = int(f["graph_node_ptr"][g]) - n0, int(f["graph_node_ptr"][g + 1]) - n0
            c, d = int(f["graph_edge_ptr"][g]) - e0, int(f["graph_edge_ptr"][g + 1]) - e0
            start = int(f["graph_start_sample"][g])
            beats.append(
                Beat(
                    lead=int(f["graph_lead"][g]),
                    index=int(f["graph_beat_index"][g]),
                    start=float(start),
                    end=float(f["graph_end_sample"][g]),
                    r_peak=float(f["graph_r_peak_sample"][g]),
                    boundary=int(f["graph_boundary_type"][g]),
                    polarity=int(f["graph_rpeak_polarity"][g]),
                    node_pos=(original[a:b] - start).astype(np.float64),
                    amp=node_x[a:b, amp_col].astype(np.float32),
                    edge_index=edges[:, c:d],
                )
            )
        return ExamTimeline(
            beats=tuple(beats),
            fs=self.fs,
            max_gap_samples=self.max_gap_samples,
            node_features=self.node_features,
            edge_attr_names=self.edge_attr_names,
            labels=self.labels[exam_idx],
        )


def beat_fields(beats: Sequence[Beat]) -> dict[str, np.ndarray]:
    """The stored graph-level fields that the loader's beat timing reads."""
    start = np.array([b.start for b in beats])
    end = np.array([b.end for b in beats])
    return {
        "graph_r_peak_sample": np.array([b.r_peak for b in beats]),
        "graph_start_sample": start,
        "graph_end_sample": end,
        "graph_boundary_type": np.array([b.boundary for b in beats], dtype=np.int64),
        "graph_rpeak_polarity": np.array([b.polarity for b in beats], dtype=np.int8),
        "graph_original_num_nodes": end - start + 1,
    }


def to_data(timeline: ExamTimeline) -> HierData:
    """The loader's exam item for ``timeline``.

    For an unedited timeline it equals ``ExamGraphDataset[e]``.
    """
    beats = timeline.beats
    lead = np.array([b.lead for b in beats], dtype=np.int64)
    beat_index = np.array([b.index for b in beats], dtype=np.int64)
    if np.any(np.diff(lead) < 0):
        raise ValueError("beats must be in lead order")
    codes = np.array([FEATURE_CODES[n] for n in timeline.node_features], dtype=np.int64)
    xs, node_ts, edges = [], [], []
    offset = 0
    for beat in beats:
        node_t = (beat.node_pos / timeline.fs).astype(np.float32)
        x = np.empty((node_t.size, codes.size), dtype=np.float32)
        fill_node_features(x, beat.amp, node_t, beat.span / timeline.fs, codes)
        xs.append(x)
        node_ts.append(node_t)
        edges.append(beat.edge_index + offset)
        offset += node_t.size
    x = np.concatenate(xs)
    node_t = np.concatenate(node_ts)
    edge_index = np.concatenate(edges, axis=1)
    edge_attr = compute_edge_attrs(edge_index, node_t, x, list(timeline.edge_attr_names))
    counts = np.array([b.node_pos.size for b in beats], dtype=np.int64)
    node_rpeak_t, beat_feat, beat_rpeak_t = beat_timing(
        lead, beat_fields(beats), counts, node_t, timeline.fs
    )
    super_edge_index, super_edge_step = _build_super_edges(lead, beat_index)
    num_subgraphs = len(beats)
    return HierData(
        x=torch.from_numpy(x),
        edge_index=torch.from_numpy(edge_index).long(),
        edge_attr=torch.from_numpy(edge_attr),
        subgraph_node_batch=torch.from_numpy(np.repeat(np.arange(num_subgraphs), counts)).long(),
        super_edge_index=torch.from_numpy(super_edge_index).long(),
        super_edge_step=torch.from_numpy(super_edge_step).long(),
        subgraph_lead=torch.from_numpy(lead).long(),
        subgraph_exam=torch.zeros(num_subgraphs, dtype=torch.long),
        subgraph_beat=torch.from_numpy(beat_index).long(),
        y=torch.from_numpy(timeline.labels.astype(np.float32)),
        node_rpeak_t=torch.from_numpy(node_rpeak_t),
        beat_feat=torch.from_numpy(beat_feat),
        beat_rpeak_t=torch.from_numpy(beat_rpeak_t),
    )


def warp_beat(beat: Beat, knots: Sequence[float], new_knots: Sequence[float]) -> Beat:
    """Move the nodes, the R peak and the end of ``beat`` by the piecewise-linear map
    from beat-local ``knots`` to ``new_knots``.

    Both run from 0, ``knots`` to the beat span, and ``new_knots`` increase. Nodes
    and edges stay the same, and the beat keeps its start.
    """
    knots_a = np.asarray(knots, dtype=np.float64)
    new_a = np.asarray(new_knots, dtype=np.float64)
    if knots_a[0] != 0.0 or new_a[0] != 0.0 or knots_a[-1] != beat.span:
        raise ValueError("knots must run from 0 to the beat span")
    if np.any(np.diff(new_a) <= 0) or np.any(np.diff(knots_a) <= 0):
        raise ValueError("the warp must be increasing")
    return replace(
        beat,
        node_pos=np.interp(beat.node_pos, knots_a, new_a),
        r_peak=beat.start + float(np.interp(beat.r_local, knots_a, new_a)),
        end=beat.start + float(new_a[-1]),
    )


def scale_beat(beat: Beat, factor: float) -> Beat:
    return warp_beat(beat, [0.0, beat.span], [0.0, beat.span * factor])


def refill_support_nodes(beat: Beat, max_gap_samples: int | None) -> Beat:
    """Apply the build's gap rule to an edited beat and rebuild its visibility graph.

    A gap of more than ``max_gap_samples`` between consecutive nodes gets evenly
    spaced support nodes with linearly interpolated amplitude, as
    :func:`dataset.kernels.turning_points` places them, and the natural visibility
    graph is rebuilt on the node order. Nodes are never removed.
    """
    if max_gap_samples is None:
        raise ValueError("the dataset has no gap rule to apply")
    pos, amp = beat.node_pos, beat.amp.astype(np.float64)
    out_pos, out_amp = [pos[:1]], [amp[:1]]
    for i in range(1, pos.size):
        gap = round(pos[i] - pos[i - 1])
        if gap > max_gap_samples:
            n_ins = (gap - 1) // max_gap_samples
            frac = np.arange(1, n_ins + 1) / (n_ins + 1)
            out_pos.append(pos[i - 1] + frac * (pos[i] - pos[i - 1]))
            out_amp.append(amp[i - 1] + frac * (amp[i] - amp[i - 1]))
        out_pos.append(pos[i : i + 1])
        out_amp.append(amp[i : i + 1])
    new_amp = np.concatenate(out_amp).astype(np.float32)
    return replace(
        beat,
        node_pos=np.concatenate(out_pos),
        amp=new_amp,
        edge_index=build_visibility_graph(new_amp.astype(np.float64)),
    )


def lay_out(beats: Sequence[Beat], slots: Sequence[Beat], gap_scale: float = 1.0) -> list[Beat]:
    """Place edited beats end to end on the exam clock, lead by lead.

    ``beats[k]`` takes the place of ``slots[k]``, the unedited beat there. The first
    beat of a lead keeps the slot's start; each later beat starts after the previous
    end by the stored distance between the two slots (one sample for adjacent
    beats) times ``gap_scale``. A beat keeps its own span and R-peak offset, and takes lead,
    index and boundary type from its slot.
    """
    if len(beats) != len(slots):
        raise ValueError("one edited beat per slot")
    out: list[Beat] = []
    for k, (beat, slot) in enumerate(zip(beats, slots, strict=True)):
        if k > 0 and slots[k - 1].lead == slot.lead:
            start = out[-1].end + (slot.start - slots[k - 1].end) * gap_scale
        else:
            start = slot.start
        out.append(
            replace(
                beat,
                lead=slot.lead,
                index=slot.index,
                boundary=slot.boundary,
                start=start,
                end=start + beat.span,
                r_peak=start + beat.r_local,
            )
        )
    return out


@torch.no_grad()
def batch_logits(
    model: torch.nn.Module,
    items: Sequence[HierData],
    device: torch.device,
    max_nodes: int = 400_000,
) -> np.ndarray:
    """fp32 logits ``[len(items), C]`` of exam items, in batches of at most
    ``max_nodes`` nodes."""
    out, chunk, nodes = [], [], 0
    for item in [*items, None]:
        if item is not None and (not chunk or nodes + item.x.shape[0] <= max_nodes):
            chunk.append(item)
            nodes += item.x.shape[0]
            continue
        if chunk:
            batch = Batch.from_data_list(chunk).to(device)
            out.append(model(**batch_to_forward_kwargs(batch)).logits.float().cpu().numpy())
        if item is not None:
            chunk, nodes = [item], item.x.shape[0]
    return np.concatenate(out, axis=0)
