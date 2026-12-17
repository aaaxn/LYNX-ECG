"""Editable compact_nodes_v2 exam timeline, Dual-NVG rebuild, and rhythm/interval counterfactuals."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from itertools import pairwise
from typing import Literal

import h5py
import numpy as np
import torch
from numba import njit

from config.train_models import SubgraphRepresentationConfig
from dataset.beats import BoundaryType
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
from explain.clinical_alignment import FIXED_PR_WINDOW, FIXED_QRS_WINDOW, FIXED_T_WINDOW
from training.beat_timing import beat_timing
from training.dataset import HierData

FEATURE_CODES = {
    "amplitude": FEATURE_AMPLITUDE,
    "t_norm_beat": FEATURE_T_NORM_BEAT,
    "dt_consecutive": FEATURE_DT_CONSECUTIVE,
}

MIN_REST_S = 0.02
FEASIBLE_UNCHANGED_FRACTION = 0.10
LANDMARK_NAMES = ("p_onset", "qrs_onset", "qrs_offset", "t_onset", "t_offset")
Segment = Literal["pr", "qrs", "t"]
_SEGMENT_LANDMARKS: dict[str, tuple[int, int]] = {"pr": (0, 1), "qrs": (1, 2), "t": (3, 4)}
_SEGMENT_WINDOWS = {"pr": FIXED_PR_WINDOW, "qrs": FIXED_QRS_WINDOW, "t": FIXED_T_WINDOW}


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


@dataclass(frozen=True)
class EditResult:
    """An edited timeline and the share of the beats the edit asked for that kept their shape."""

    timeline: ExamTimeline
    unchanged_fraction: float
    n_asked: int = 0
    n_unchanged: int = 0
    achieved_bpm: float | None = None
    achieved_rr_cv: float | None = None
    target_reached: bool = True

    @property
    def feasible(self) -> bool:
        """At most 10% of the asked beats were left unedited and the target was reached."""
        return (
            self.n_asked > 0
            and self.unchanged_fraction <= FEASIBLE_UNCHANGED_FRACTION
            and self.target_reached
        )


def _edit_result(timeline: ExamTimeline, n_asked: int, n_unchanged: int) -> EditResult:
    frac = 1.0 if n_asked == 0 else n_unchanged / n_asked
    return EditResult(
        timeline=timeline,
        unchanged_fraction=frac,
        n_asked=n_asked,
        n_unchanged=n_unchanged,
        achieved_bpm=measured_heart_rate_bpm(timeline),
        achieved_rr_cv=measured_rr_cv(timeline),
    )


def lead_groups(timeline: ExamTimeline) -> dict[int, list[int]]:
    """Beat positions of each lead, in timeline order."""
    groups: dict[int, list[int]] = {}
    for k, beat in enumerate(timeline.beats):
        groups.setdefault(beat.lead, []).append(k)
    return groups


def _interior(beat: Beat) -> bool:
    return beat.boundary == BoundaryType.MIDDLE


def rr_intervals_s(timeline: ExamTimeline) -> np.ndarray:
    """Consecutive R-R intervals in seconds, concatenated over leads."""
    parts = [
        np.diff(np.array([timeline.beats[k].r_peak for k in idx], dtype=np.float64))
        for idx in lead_groups(timeline).values()
    ]
    rr = np.concatenate(parts) if parts else np.empty(0, dtype=np.float64)
    return rr / timeline.fs


def measured_heart_rate_bpm(timeline: ExamTimeline) -> float:
    """60 over the median R-R interval across leads; NaN without any R-R interval."""
    rr = rr_intervals_s(timeline)
    return float(60.0 / np.median(rr)) if rr.size else float("nan")


def measured_rr_cv(timeline: ExamTimeline) -> float:
    """Coefficient of variation (population std over mean) of the R-R intervals across leads."""
    rr = rr_intervals_s(timeline)
    return float(np.std(rr) / np.mean(rr)) if rr.size else float("nan")


def _drop_empty_pieces(
    knots: Sequence[float], new_knots: Sequence[float]
) -> tuple[list[float], list[float]]:
    out_k, out_n = [float(knots[0])], [float(new_knots[0])]
    for a, b in zip(knots[1:], new_knots[1:], strict=True):
        if a > out_k[-1]:
            out_k.append(float(a))
            out_n.append(float(b))
    return out_k, out_n


def _warp_pieces(
    beat: Beat, knots: Sequence[float], new_knots: Sequence[float], *, adjacency: str
) -> Beat:
    """:func:`warp_beat` with zero-length pieces dropped; the beat itself if nothing moves."""
    k, n = _drop_empty_pieces(knots, new_knots)
    if k == n:
        return beat
    return warp_beat(beat, k, n, adjacency=adjacency, rebuild_edges=True)


def _check_landmarks(timeline: ExamTimeline, landmarks: np.ndarray) -> np.ndarray:
    marks = np.asarray(landmarks, dtype=np.float64)
    if marks.shape != (len(timeline.beats), len(LANDMARK_NAMES)):
        raise ValueError(
            f"landmarks must have shape ({len(timeline.beats)}, {len(LANDMARK_NAMES)}), "
            f"got {marks.shape}"
        )
    return marks


def _landmarks_ordered(marks: np.ndarray, span: float) -> bool:
    """Finite landmarks are non-decreasing and inside ``[0, span]``."""
    f = marks[np.isfinite(marks)]
    return f.size == 0 or bool(np.all(np.diff(f) >= 0) and f[0] >= 0.0 and f[-1] <= span)


def equalize_rr(timeline: ExamTimeline) -> ExamTimeline:
    """Put every lead's R peaks on a uniform grid at the median R-R across leads.

    The first R peak of each lead stays and the stored gaps between beats are kept.
    Every R-R is split at one post-R fraction, the median of the stored ones, so
    interior beats all span the median R-R less the gap; each beat's pre-R and post-R
    parts are scaled linearly and its Dual-NVG edges rebuilt. Beats stay contiguous
    and non-overlapping, and ``beat_span``, ``rr_prev``, ``rr_next`` and ``hr_local``
    agree.
    """
    rr = rr_intervals_s(timeline)
    if rr.size == 0:
        return timeline
    med = float(np.median(rr)) * timeline.fs
    adjacency = timeline.representation.adjacency
    groups = [[timeline.beats[k] for k in idx] for idx in lead_groups(timeline).values()]
    fractions = [
        (a.end - a.r_peak) / (b.r_peak - a.r_peak) for lead in groups for a, b in pairwise(lead)
    ]
    alpha = float(np.median(fractions))
    out: list[Beat] = []
    for lead in groups:
        pre = [b.r_local for b in lead]
        post = [b.end - b.r_peak for b in lead]
        new_pre, new_post = list(pre), list(post)
        for j in range(len(lead) - 1):
            room = med - (lead[j + 1].start - lead[j].end)
            if room <= 0 or post[j] <= 0 or pre[j + 1] <= 0:
                raise ValueError(f"cannot fit beats {j} and {j + 1} into a {med} sample R-R")
            new_post[j], new_pre[j + 1] = alpha * room, (1.0 - alpha) * room
        for j, beat in enumerate(lead):
            warped = _warp_pieces(
                beat,
                [0.0, pre[j], beat.span],
                [0.0, new_pre[j], new_pre[j] + new_post[j]],
                adjacency=adjacency,
            )
            r = lead[0].r_peak + j * med
            out.append(replace(warped, start=r - new_pre[j], r_peak=r, end=r + new_post[j]))
    return timeline.with_beats(out)


def uniform_rate(timeline: ExamTimeline, target_bpm: float) -> ExamTimeline:
    """Set the measured heart rate to ``target_bpm`` by scaling all beats and gaps.

    Each lead keeps its first beat start; PR, QRS and QT scale with the rate.
    """
    if target_bpm <= 0:
        raise ValueError(f"target_bpm must be > 0, got {target_bpm}")
    hr = measured_heart_rate_bpm(timeline)
    if not np.isfinite(hr):
        raise ValueError("uniform_rate needs at least one R-R interval")
    return scale_rate(timeline, target_bpm / hr)


def shuffled_beats(timeline: ExamTimeline, rng: np.random.Generator) -> ExamTimeline:
    """Interior beats in a random order, one permutation shared by leads with the same beats."""
    inner = [
        [k for k in idx if _interior(timeline.beats[k])] for idx in lead_groups(timeline).values()
    ]
    indices = [[timeline.beats[k].index for k in ks] for ks in inner]
    shared = (
        rng.permutation(len(indices[0]))
        if indices and all(ix == indices[0] for ix in indices)
        else None
    )
    beats = list(timeline.beats)
    for ks in inner:
        order = shared if shared is not None else rng.permutation(len(ks))
        for k, src in zip(ks, order.tolist(), strict=True):
            beats[k] = timeline.beats[ks[src]]
    return timeline.with_beats(lay_out(beats, timeline.beats))


def template_beats(timeline: ExamTimeline, *, keep_rr: bool = False) -> ExamTimeline:
    """Every interior beat of a lead replaced by the lead's median-span interior beat.

    With ``keep_rr`` each copy is warped onto the replaced beat's R peak and span
    (pre-R and post-R parts scaled separately, Dual-NVG rebuilt), so the stored R-R
    sequence is kept exactly; without it every interior beat has the template span.
    """
    adjacency = timeline.representation.adjacency
    beats = list(timeline.beats)
    for idx in lead_groups(timeline).values():
        inner = [k for k in idx if _interior(timeline.beats[k])]
        if not inner:
            continue
        med = float(np.median([timeline.beats[k].span for k in inner]))
        tpl = timeline.beats[min(inner, key=lambda k: (abs(timeline.beats[k].span - med), k))]
        for k in inner:
            beat = timeline.beats[k]
            beats[k] = (
                _warp_pieces(
                    tpl,
                    [0.0, tpl.r_local, tpl.span],
                    [0.0, beat.r_local, beat.span],
                    adjacency=adjacency,
                )
                if keep_rr
                else tpl
            )
    return timeline.with_beats(lay_out(beats, timeline.beats))


def interval_preserving_rate(
    timeline: ExamTimeline,
    landmarks: np.ndarray,
    target_bpm: float,
    *,
    min_rest_s: float = MIN_REST_S,
) -> EditResult:
    """Set every interior R-R interval to ``60 / target_bpm`` through diastole only.

    ``landmarks`` ``[S, 5]`` are beat-local samples (:data:`LANDMARK_NAMES`, NaN if
    missing). Each interior beat receives a shared target span and centered R offset
    across all leads so cross-lead R peaks stay synchronized and consecutive R-R
    intervals equal ``60 / target_bpm``. P onset to T offset translates rigidly with
    exact 1:1 duration; only the pre-P and post-T diastoles adjust. First and last
    beats also adjust their interior-facing diastole when feasible so the boundary
    R-R intervals match ``target_bpm`` without counting toward ``n_asked``.
    """
    if target_bpm <= 0:
        raise ValueError(f"target_bpm must be > 0, got {target_bpm}")
    marks = _check_landmarks(timeline, landmarks)
    fs = timeline.fs
    target_rr = fs * 60.0 / float(target_bpm)
    floor = min_rest_s * fs
    half_floor = 0.5 * floor
    adjacency = timeline.representation.adjacency
    beats = list(timeline.beats)
    n_asked = n_unchanged = 0

    groups = lead_groups(timeline)
    next_in_lead: dict[int, int | None] = {}
    by_index: dict[int, list[int]] = {}
    for idx in groups.values():
        for pos_in_lead, k in enumerate(idx):
            next_in_lead[k] = idx[pos_in_lead + 1] if pos_in_lead + 1 < len(idx) else None
            by_index.setdefault(timeline.beats[k].index, []).append(k)

    candidate_r_fracs: list[float] = []
    for idx in groups.values():
        for k in idx:
            beat = timeline.beats[k]
            if not _interior(beat):
                continue
            p_on, t_off = float(marks[k, 0]), float(marks[k, 4])
            if not (
                _landmarks_ordered(marks[k], beat.span)
                and np.isfinite(p_on)
                and np.isfinite(t_off)
                and 0.0 < p_on < beat.r_local < t_off < beat.span
            ):
                continue
            nxt_k = next_in_lead[k]
            gap = timeline.beats[nxt_k].start - beat.end if nxt_k is not None else 0.0
            new_span = target_rr - gap
            core_pre = beat.r_local - p_on
            core_post = t_off - beat.r_local
            new_rest = new_span - (core_pre + core_post)
            if new_span > 0.0 and new_rest > 0.0:
                old_rest = beat.span - (core_pre + core_post)
                pre_share = (p_on / old_rest) if old_rest > 0.0 else 0.5
                candidate_r_fracs.append((core_pre + pre_share * new_rest) / new_span)
    shared_r_frac = float(np.median(candidate_r_fracs)) if candidate_r_fracs else 0.5

    sorted_indices = sorted(by_index)
    edited_indices: set[int] = set()
    for b_idx in sorted_indices:
        ks = by_index[b_idx]
        if not all(_interior(timeline.beats[k]) for k in ks):
            continue
        n_asked += len(ks)
        warped: dict[int, Beat] = {}
        ok = True
        for k in ks:
            beat = timeline.beats[k]
            p_on, t_off = float(marks[k, 0]), float(marks[k, 4])
            if not (
                _landmarks_ordered(marks[k], beat.span)
                and np.isfinite(p_on)
                and np.isfinite(t_off)
                and 0.0 < p_on < beat.r_local < t_off < beat.span
            ):
                ok = False
                break
            nxt_k = next_in_lead[k]
            gap = timeline.beats[nxt_k].start - beat.end if nxt_k is not None else 0.0
            new_span = target_rr - gap
            new_r = shared_r_frac * new_span
            core_pre = beat.r_local - p_on
            core_post = t_off - beat.r_local
            old_pre = p_on
            old_post = beat.span - t_off
            new_pre = new_r - core_pre
            new_post = (new_span - new_r) - core_post
            if (
                new_span <= 0.0
                or new_pre < min(half_floor, old_pre)
                or new_post < min(half_floor, old_post)
                or (new_pre + new_post) < min(floor, old_pre + old_post)
            ):
                ok = False
                break
            warped[k] = _warp_pieces(
                beat,
                [0.0, p_on, beat.r_local, t_off, beat.span],
                [0.0, new_pre, new_r, new_r + core_post, new_span],
                adjacency=adjacency,
            )
        if ok:
            for k, wb in warped.items():
                beats[k] = wb
            edited_indices.add(b_idx)
        else:
            n_unchanged += len(ks)

    if len(sorted_indices) >= 3:
        first_idx = sorted_indices[0]
        if sorted_indices[1] in edited_indices:
            first_ks = by_index[first_idx]
            warped_first: dict[int, Beat] = {}
            ok_first = True
            for k in first_ks:
                first_b = timeline.beats[k]
                nxt_k = next_in_lead[k]
                if first_b.boundary != BoundaryType.FIRST or nxt_k is None:
                    ok_first = False
                    break
                t_off = float(marks[k, 4])
                gap0 = timeline.beats[nxt_k].start - first_b.end
                post_target = (1.0 - shared_r_frac) * (target_rr - gap0)
                if not (
                    _landmarks_ordered(marks[k], first_b.span)
                    and np.isfinite(t_off)
                    and first_b.r_local < t_off < first_b.span
                ):
                    ok_first = False
                    break
                core_post = t_off - first_b.r_local
                old_post = first_b.span - t_off
                new_post = post_target - core_post
                if new_post < min(half_floor, old_post):
                    ok_first = False
                    break
                warped_first[k] = _warp_pieces(
                    first_b,
                    [0.0, t_off, first_b.span],
                    [0.0, t_off, first_b.r_local + post_target],
                    adjacency=adjacency,
                )
            if ok_first:
                for k, wb in warped_first.items():
                    beats[k] = wb

        last_idx = sorted_indices[-1]
        if sorted_indices[-2] in edited_indices:
            last_ks = by_index[last_idx]
            prev_by_lead = {
                timeline.beats[k].lead: timeline.beats[k] for k in by_index[sorted_indices[-2]]
            }
            warped_last: dict[int, Beat] = {}
            ok_last = True
            for k in last_ks:
                last_b = timeline.beats[k]
                prev_b = prev_by_lead.get(last_b.lead)
                if last_b.boundary != BoundaryType.LAST or prev_b is None:
                    ok_last = False
                    break
                p_on = float(marks[k, 0])
                gap_prev = last_b.start - prev_b.end
                pre_target = shared_r_frac * (target_rr - gap_prev)
                if not (
                    _landmarks_ordered(marks[k], last_b.span)
                    and np.isfinite(p_on)
                    and 0.0 < p_on < last_b.r_local
                ):
                    ok_last = False
                    break
                core_pre = last_b.r_local - p_on
                old_pre = p_on
                new_pre = pre_target - core_pre
                if new_pre < min(half_floor, old_pre):
                    ok_last = False
                    break
                post_r = last_b.span - last_b.r_local
                warped_last[k] = _warp_pieces(
                    last_b,
                    [0.0, p_on, last_b.r_local, last_b.span],
                    [0.0, new_pre, pre_target, pre_target + post_r],
                    adjacency=adjacency,
                )
            if ok_last:
                for k, wb in warped_last.items():
                    beats[k] = wb

    out_tl = timeline.with_beats(lay_out(beats, timeline.beats))
    res = _edit_result(out_tl, n_asked, n_unchanged)
    rate_tol = max(2.0, 0.05 * target_bpm)
    rate_ok = (
        res.achieved_bpm is not None
        and np.isfinite(res.achieved_bpm)
        and abs(res.achieved_bpm - target_bpm) <= rate_tol
    )
    return replace(res, target_reached=rate_ok)


def _fixed_hr_knots(
    beat: Beat,
    segment: Segment,
    factor: float,
    marks: np.ndarray | None,
    fs: float,
    floor: float,
) -> tuple[list[float], list[float]] | None:
    """Warp knots that scale ``segment`` and absorb the change into diastole, or ``None``."""
    span, r = beat.span, beat.r_local
    if marks is None:
        window = _SEGMENT_WINDOWS[segment]
        lo, hi = r + window.lo * fs, r + window.hi * fs
    else:
        if not _landmarks_ordered(marks, span):
            return None
        a, b = _SEGMENT_LANDMARKS[segment]
        lo, hi = float(marks[a]), float(marks[b])
    if not (np.isfinite(lo) and np.isfinite(hi) and 0.0 < lo < hi < span):
        return None

    def fits(old: float, new: float) -> bool:
        return new >= min(floor, old)

    if segment == "pr":
        new_lo = hi - (hi - lo) * factor
        if hi > r or not fits(lo, new_lo):
            return None
        return [0.0, lo, hi, span], [0.0, new_lo, hi, span]
    if segment == "t":
        new_hi = lo + (hi - lo) * factor
        if lo < r or not fits(span - hi, span - new_hi):
            return None
        return [0.0, lo, hi, span], [0.0, lo, new_hi, span]
    if not lo < r < hi:
        return None
    d_left, d_right = (r - lo) * (factor - 1.0), (hi - r) * (factor - 1.0)
    if marks is not None:
        p_on, t_off = float(marks[0]), float(marks[4])
        if not (np.isfinite(p_on) and np.isfinite(t_off) and 0.0 < p_on < lo and hi < t_off < span):
            return None
        if not (fits(p_on, p_on - d_left) and fits(span - t_off, span - t_off - d_right)):
            return None
        return (
            [0.0, p_on, lo, r, hi, t_off, span],
            [0.0, p_on - d_left, lo - d_left, r, hi + d_right, t_off + d_right, span],
        )
    if not (fits(lo, lo - d_left) and fits(span - hi, span - hi - d_right)):
        return None
    return [0.0, lo, r, hi, span], [0.0, lo - d_left, r, hi + d_right, span]


def scale_segment_fixed_hr(
    timeline: ExamTimeline,
    segment: Segment,
    factor: float,
    *,
    landmarks: np.ndarray | None = None,
    min_rest_s: float = MIN_REST_S,
) -> EditResult:
    """Scale one segment of every interior beat by ``factor`` with start, R peak and end fixed.

    The segment is PR (P onset to QRS onset), QRS or T (T onset to T offset) from
    ``landmarks`` ``[S, 5]``, or the fixed R-relative window of
    :mod:`explain.clinical_alignment` without them. Only interior beats are edited
    and counted in ``n_asked`` (matching :func:`interval_preserving_rate`). When
    ``landmarks`` are supplied for QRS, both P onset and T offset must be finite and
    strictly inside the beat so PR and T translate rigidly without distortion.
    """
    if segment not in _SEGMENT_LANDMARKS:
        raise ValueError(f"segment must be one of {sorted(_SEGMENT_LANDMARKS)}, got {segment!r}")
    if factor <= 0:
        raise ValueError(f"factor must be > 0, got {factor}")
    marks = None if landmarks is None else _check_landmarks(timeline, landmarks)
    floor = min_rest_s * timeline.fs
    adjacency = timeline.representation.adjacency
    beats = list(timeline.beats)
    n_asked = n_unchanged = 0
    for k, beat in enumerate(timeline.beats):
        if not _interior(beat):
            continue
        n_asked += 1
        knots = _fixed_hr_knots(
            beat, segment, factor, None if marks is None else marks[k], timeline.fs, floor
        )
        if knots is None:
            n_unchanged += 1
            continue
        warped = _warp_pieces(beat, *knots, adjacency=adjacency)
        if warped is not beat:
            beats[k] = replace(warped, r_peak=beat.r_peak, end=beat.end)
    return _edit_result(timeline.with_beats(beats), n_asked, n_unchanged)


def scale_segment(timeline: ExamTimeline, lo_s: float, hi_s: float, factor: float) -> ExamTimeline:
    """Stretch or compress an R-relative segment ``[lo_s, hi_s]`` and rebuild Dual-NVG edges.

    This changes each beat's span, and with it R-R and heart rate; for counterfactuals
    at a fixed heart rate use :func:`scale_segment_fixed_hr`.
    """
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
