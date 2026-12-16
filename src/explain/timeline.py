"""Editable compact_nodes_v2 exam timeline, Dual-NVG rebuild, and rhythm/interval counterfactuals."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace

import h5py
import numpy as np
import torch
from numba import njit

from config.train_models import SubgraphRepresentationConfig
from dataset.kernels import (
    FEATURE_AMPLITUDE,
    FEATURE_DT_CONSECUTIVE,
    FEATURE_T_NORM_BEAT,
    fill_node_features,
)
from dataset.nvg_int import build_dual_nvg_time_int_batch, build_nvg_time_int_batch
from dataset.schema import (
    active_lead_positions,
    beat_boundary_types,
    derive_edge_attrs,
    require_dataset_contract,
)
from training.beat_timing import beat_timing
from training.dataset import HierData

FEATURE_CODES = {
    "amplitude": FEATURE_AMPLITUDE,
    "t_norm_beat": FEATURE_T_NORM_BEAT,
    "dt_consecutive": FEATURE_DT_CONSECUTIVE,
}


def rebuild_dual_nvg(t: np.ndarray, y: np.ndarray, dual: bool = True) -> np.ndarray:
    """Build exact ``src < dst`` Dual-NVG (or upper-NVG) edge_index for one float64 beat."""
    return rebuild_dual_nvg_batch(
        np.ascontiguousarray(t, dtype=np.float64),
        np.ascontiguousarray(y, dtype=np.float64),
        np.array([0, t.size], dtype=np.int64),
        dual=dual,
    )


@njit(cache=True)
def rebuild_dual_nvg_batch(
    t: np.ndarray, y: np.ndarray, node_ptr: np.ndarray, dual: bool = True
) -> np.ndarray:
    """Build batched exam-local ``src < dst`` Dual-NVG edges across contiguous beats."""
    n_graphs = node_ptr.size - 1
    total_cap = 0
    for g in range(n_graphs):
        m = node_ptr[g + 1] - node_ptr[g]
        if m > 1:
            total_cap += m * (m - 1) // 2
    out = np.empty((2, total_cap), np.int64)
    pos = 0
    for g in range(n_graphs):
        lo = node_ptr[g]
        hi = node_ptr[g + 1]
        m = hi - lo
        if m <= 1:
            continue
        for i in range(m - 1):
            ti = t[lo + i]
            yi = y[lo + i]
            up_dy = y[lo + i + 1] - yi
            up_dt = t[lo + i + 1] - ti
            lo_dy = up_dy
            lo_dt = up_dt
            out[0, pos] = lo + i
            out[1, pos] = lo + i + 1
            pos += 1
            for j in range(i + 2, m):
                dy = y[lo + j] - yi
                dt = t[lo + j] - ti
                vis = False
                if dy * up_dt > up_dy * dt:
                    up_dy = dy
                    up_dt = dt
                    vis = True
                if dual and dy * lo_dt < lo_dy * dt:
                    lo_dy = dy
                    lo_dt = dt
                    vis = True
                if vis:
                    out[0, pos] = lo + i
                    out[1, pos] = lo + j
                    pos += 1
    return out[:, :pos].copy()


@dataclass(frozen=True)
class Beat:
    """One beat graph. ``start``, ``end``, ``r_peak`` are exam samples; ``node_pos`` is from ``start``."""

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
    node_t_u16: np.ndarray | None = None
    node_y_i16: np.ndarray | None = None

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
    node_features: tuple[str, ...]
    edge_attr_names: tuple[str, ...]
    labels: np.ndarray
    representation: SubgraphRepresentationConfig = field(
        default_factory=SubgraphRepresentationConfig
    )

    def with_beats(self, beats: Sequence[Beat]) -> ExamTimeline:
        return replace(self, beats=tuple(beats))


def exact_node_coords(timeline: ExamTimeline) -> tuple[np.ndarray, np.ndarray] | None:
    """Return exact integer ``(t_u16, y_i16)`` arrays if all beats preserve them."""
    if any(b.node_t_u16 is None or b.node_y_i16 is None for b in timeline.beats):
        return None
    t = np.concatenate([b.node_t_u16 for b in timeline.beats if b.node_t_u16 is not None])
    y = np.concatenate([b.node_y_i16 for b in timeline.beats if b.node_y_i16 is not None])
    return np.ascontiguousarray(t, dtype=np.uint16), np.ascontiguousarray(y, dtype=np.int16)


class TimelineSource:
    """Reads editable :class:`ExamTimeline` objects directly from a ``compact_nodes_v2`` HDF5."""

    def __init__(
        self,
        h5: h5py.File,
        *,
        representation: SubgraphRepresentationConfig | None = None,
    ) -> None:
        require_dataset_contract(h5, h5.filename)
        self.h5 = h5
        self.representation = (
            representation if representation is not None else SubgraphRepresentationConfig()
        )
        self.fs = float(h5.attrs["sampling_rate"])
        self.quant_scale = float(h5.attrs["amplitude_quant_scale"])
        self.graph_leads = np.asarray(h5.attrs["graph_leads"], dtype=np.int64)
        self.node_features = tuple(str(n) for n in h5.attrs["node_feature_names"])
        self.edge_attr_names = tuple(str(n) for n in h5.attrs["edge_attr_names"])
        self.exam_beat_ptr = np.asarray(h5["exam_beat_ptr"][:], dtype=np.int64)
        self.exam_graph_ptr = np.asarray(h5["exam_graph_ptr"][:], dtype=np.int64)
        self.exam_node_ptr = np.asarray(h5["exam_node_ptr"][:], dtype=np.int64)
        self.exam_lead_mask = np.asarray(h5["exam_lead_mask"][:], dtype=np.uint16)
        self.exam_lead_polarity = np.asarray(h5["exam_lead_polarity"][:], dtype=np.int8)
        self.beat_start = np.asarray(h5["beat_start"][:], dtype=np.int64)
        self.beat_end = np.asarray(h5["beat_end"][:], dtype=np.int64)
        self.beat_rpeak = np.asarray(h5["beat_rpeak"][:], dtype=np.int64)
        self.graph_n_nodes = np.asarray(h5["graph_n_nodes"][:], dtype=np.int64)
        self.labels = np.asarray(h5["exam_labels"][:], dtype=np.uint8)

    def __len__(self) -> int:
        return int(self.labels.shape[0])

    def exam(self, exam_idx: int) -> ExamTimeline:
        g0, g1 = int(self.exam_graph_ptr[exam_idx]), int(self.exam_graph_ptr[exam_idx + 1])
        b0, b1 = int(self.exam_beat_ptr[exam_idx]), int(self.exam_beat_ptr[exam_idx + 1])
        n0, n1 = int(self.exam_node_ptr[exam_idx]), int(self.exam_node_ptr[exam_idx + 1])
        n_beats = b1 - b0
        pos = active_lead_positions(int(self.exam_lead_mask[exam_idx]), int(self.graph_leads.size))
        leads = self.graph_leads[pos]
        pols = self.exam_lead_polarity[exam_idx, pos]
        btypes = beat_boundary_types(n_beats)

        t_u16 = np.asarray(self.h5["node_t_sample"][n0:n1], dtype=np.uint16)
        y_i16 = np.asarray(self.h5["node_y_q"][n0:n1], dtype=np.int16)
        counts = self.graph_n_nodes[g0:g1]
        node_ptr = np.empty(counts.size + 1, dtype=np.int64)
        node_ptr[0] = 0
        np.cumsum(counts, dtype=np.int64, out=node_ptr[1:])

        adj = self.representation.adjacency
        edges_local: np.ndarray | None = None
        edge_ptr: np.ndarray | None = None
        if adj != "temporal_chain":
            builder = (
                build_dual_nvg_time_int_batch
                if adj == "dual_visibility"
                else build_nvg_time_int_batch
            )
            edges_local, edge_counts = builder(t_u16, y_i16, node_ptr)
            edge_ptr = np.empty(edge_counts.size + 1, dtype=np.int64)
            edge_ptr[0] = 0
            np.cumsum(edge_counts, dtype=np.int64, out=edge_ptr[1:])

        beats: list[Beat] = []
        g = 0
        for lead_i, pol in zip(leads.tolist(), pols.tolist(), strict=True):
            for b in range(n_beats):
                a, z = int(node_ptr[g]), int(node_ptr[g + 1])
                if adj == "temporal_chain":
                    m = z - a
                    beat_edges = (
                        np.stack(
                            [np.arange(m - 1, dtype=np.int64), np.arange(1, m, dtype=np.int64)]
                        )
                        if m > 1
                        else np.empty((2, 0), dtype=np.int64)
                    )
                else:
                    assert edges_local is not None and edge_ptr is not None
                    ea, ez = int(edge_ptr[g]), int(edge_ptr[g + 1])
                    beat_edges = edges_local[:, ea:ez].astype(np.int64)
                beats.append(
                    Beat(
                        lead=int(lead_i),
                        index=b,
                        start=float(self.beat_start[b0 + b]),
                        end=float(self.beat_end[b0 + b]),
                        r_peak=float(self.beat_rpeak[b0 + b]),
                        boundary=int(btypes[b]),
                        polarity=int(pol),
                        node_pos=t_u16[a:z].astype(np.float64),
                        amp=(y_i16[a:z].astype(np.float32) / np.float32(self.quant_scale)),
                        edge_index=beat_edges,
                        node_t_u16=t_u16[a:z].copy(),
                        node_y_i16=y_i16[a:z].copy(),
                    )
                )
                g += 1
        return ExamTimeline(
            beats=tuple(beats),
            fs=self.fs,
            node_features=self.node_features,
            edge_attr_names=self.edge_attr_names,
            labels=self.labels[exam_idx],
            representation=self.representation,
        )


def beat_fields(beats: Sequence[Beat]) -> dict[str, np.ndarray]:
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
    """Convert ``timeline`` to a LYNX v3 :class:`HierData` matching ``ExamGraphDataset[e]``."""
    beats = timeline.beats
    lead = np.array([b.lead for b in beats], dtype=np.int64)
    seen: set[int] = set()
    prev: int | None = None
    for li in lead.tolist():
        if li != prev:
            if li in seen:
                raise ValueError("beats of each lead must be contiguous")
            seen.add(li)
            prev = li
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
    if timeline.representation.edge_attributes == "zero":
        edge_attr = np.zeros((edge_index.shape[1], len(timeline.edge_attr_names)), dtype=np.float32)
    else:
        edge_attr = derive_edge_attrs(edge_index, node_t, x, list(timeline.edge_attr_names))
    counts = np.array([b.node_pos.size for b in beats], dtype=np.int64)
    node_rpeak_t, beat_feat, beat_rpeak_t = beat_timing(
        lead, beat_fields(beats), counts, node_t, timeline.fs
    )
    num_subgraphs = len(beats)
    return HierData(
        x=torch.from_numpy(x),
        edge_index=torch.from_numpy(edge_index).long(),
        edge_attr=torch.from_numpy(edge_attr),
        subgraph_node_batch=torch.from_numpy(np.repeat(np.arange(num_subgraphs), counts)).long(),
        subgraph_lead=torch.from_numpy(lead).long(),
        subgraph_exam=torch.zeros(num_subgraphs, dtype=torch.long),
        y=torch.from_numpy(timeline.labels.astype(np.float32)),
        node_rpeak_t=torch.from_numpy(node_rpeak_t),
        beat_feat=torch.from_numpy(beat_feat),
        beat_rpeak_t=torch.from_numpy(beat_rpeak_t),
    )


def warp_beat(
    beat: Beat,
    knots: Sequence[float],
    new_knots: Sequence[float],
    *,
    adjacency: str = "dual_visibility",
    rebuild_edges: bool = True,
) -> Beat:
    """Piecewise-linearly warp node positions, R-peak, and end, rebuilding beat edges."""
    knots_a = np.asarray(knots, dtype=np.float64)
    new_a = np.asarray(new_knots, dtype=np.float64)
    if knots_a[0] != 0.0 or new_a[0] != 0.0 or knots_a[-1] != beat.span:
        raise ValueError("knots must run from 0 to the beat span")
    if np.any(np.diff(new_a) <= 0) or np.any(np.diff(knots_a) <= 0):
        raise ValueError("the warp must be strictly increasing")
    new_pos = np.interp(beat.node_pos, knots_a, new_a)
    if not rebuild_edges or adjacency == "temporal_chain":
        new_edges = beat.edge_index
    else:
        new_edges = rebuild_dual_nvg(
            new_pos, beat.amp.astype(np.float64), dual=(adjacency == "dual_visibility")
        )
    return replace(
        beat,
        node_pos=new_pos,
        r_peak=beat.start + float(np.interp(beat.r_local, knots_a, new_a)),
        end=beat.start + float(new_a[-1]),
        edge_index=new_edges,
        node_t_u16=None,
        node_y_i16=None,
    )


def scale_beat(beat: Beat, factor: float, *, adjacency: str = "dual_visibility") -> Beat:
    return warp_beat(
        beat,
        [0.0, beat.span],
        [0.0, beat.span * factor],
        adjacency=adjacency,
        rebuild_edges=False,
    )


def lay_out(beats: Sequence[Beat], slots: Sequence[Beat], gap_scale: float = 1.0) -> list[Beat]:
    """Place edited beats end-to-end on the exam clock, lead by lead."""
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


def scale_rate(timeline: ExamTimeline, rate_factor: float) -> ExamTimeline:
    """Scale heart rate by ``rate_factor`` (>1 faster, <1 slower) across every lead."""
    if rate_factor <= 0:
        raise ValueError(f"rate_factor must be > 0, got {rate_factor}")
    time_scale = 1.0 / float(rate_factor)
    scaled = [
        scale_beat(b, time_scale, adjacency=timeline.representation.adjacency)
        for b in timeline.beats
    ]
    return timeline.with_beats(lay_out(scaled, timeline.beats, gap_scale=time_scale))


def equalize_rr(timeline: ExamTimeline) -> ExamTimeline:
    """Place every beat's R-peak on a uniform median-RR grid while keeping beat morphology."""
    lead0 = timeline.beats[0].lead
    lead0_beats = [b for b in timeline.beats if b.lead == lead0]
    if len(lead0_beats) < 3:
        return timeline
    r_peaks = np.array([b.r_peak for b in lead0_beats], dtype=np.float64)
    med_rr = float(np.median(np.diff(r_peaks)))
    r0 = r_peaks[0]
    out: list[Beat] = []
    for b in timeline.beats:
        new_r = r0 + b.index * med_rr
        shift = new_r - b.r_peak
        out.append(replace(b, start=b.start + shift, end=b.end + shift, r_peak=new_r))
    return timeline.with_beats(out)


def scale_segment(timeline: ExamTimeline, lo_s: float, hi_s: float, factor: float) -> ExamTimeline:
    """Stretch or compress an R-relative segment ``[lo_s, hi_s]`` and rebuild Dual-NVG edges."""
    if lo_s >= hi_s or factor <= 0:
        raise ValueError(f"invalid segment warp [{lo_s}, {hi_s}] x {factor}")
    edited: list[Beat] = []
    for beat in timeline.beats:
        a = float(np.clip(beat.r_local + lo_s * timeline.fs, 0.0, beat.span))
        b = float(np.clip(beat.r_local + hi_s * timeline.fs, 0.0, beat.span))
        if b - a <= 1e-6:
            edited.append(beat)
            continue
        knots = [0.0]
        new_knots = [0.0]
        if a > 0.0:
            knots.append(a)
            new_knots.append(a)
        seg_new = (b - a) * factor
        knots.append(b)
        new_knots.append(new_knots[-1] + seg_new)
        if b < beat.span:
            knots.append(beat.span)
            new_knots.append(new_knots[-1] + (beat.span - b))
        edited.append(
            warp_beat(
                beat,
                knots,
                new_knots,
                adjacency=timeline.representation.adjacency,
                rebuild_edges=True,
            )
        )
    return timeline.with_beats(lay_out(edited, timeline.beats))
