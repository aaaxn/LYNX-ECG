"""Editable beat graphs of one exam, its model inputs, and rhythm and interval counterfactuals."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from itertools import pairwise
from typing import Any

import h5py
import numpy as np
import torch
from numba import njit

from lynx_ecg.config.training import SubgraphRepresentationConfig
from lynx_ecg.data.beats import BoundaryType
from lynx_ecg.data.schema import active_lead_positions, beat_boundary_types, derive_edge_attrs
from lynx_ecg.data.visibility import dual_visibility_edges, upper_visibility_edges
from lynx_ecg.explain.regions import REGION_WINDOWS
from lynx_ecg.model.lynx import BEAT_FEATURE_NAMES

LANDMARK_NAMES = ("p_onset", "qrs_onset", "qrs_offset", "t_onset", "t_offset")
_SEGMENT_LANDMARKS = {"pr": (0, 1), "qrs": (1, 2), "t": (3, 4)}
MIN_REST_S = 0.02
FEASIBLE_UNCHANGED_FRACTION = 0.10


@njit(cache=True)
def rebuild_visibility(t: np.ndarray, y: np.ndarray, dual: bool = True) -> np.ndarray:
    """Dual (or upper) visibility edges ``src < dst`` of one beat with float coordinates."""
    n = t.size
    out = np.empty((2, n * (n - 1) // 2), np.int64)
    pos = 0
    for i in range(n - 1):
        up_dy = low_dy = y[i + 1] - y[i]
        up_dt = low_dt = t[i + 1] - t[i]
        out[0, pos] = i
        out[1, pos] = i + 1
        pos += 1
        for j in range(i + 2, n):
            dy = y[j] - y[i]
            dt = t[j] - t[i]
            visible = False
            if dy * up_dt > up_dy * dt:
                up_dy = dy
                up_dt = dt
                visible = True
            if dual and dy * low_dt < low_dy * dt:
                low_dy = dy
                low_dt = dt
                visible = True
            if visible:
                out[0, pos] = i
                out[1, pos] = j
                pos += 1
    return out[:, :pos].copy()


def chain_edges(graph_of_node: np.ndarray) -> np.ndarray:
    """Edges between consecutive nodes of the same beat."""
    src = np.flatnonzero(graph_of_node[1:] == graph_of_node[:-1])
    return np.stack([src, src + 1])


def stored_edges(
    adjacency: str, t_u16: np.ndarray, y_i16: np.ndarray, counts: np.ndarray
) -> np.ndarray:
    """Exam-local edges of stored integer nodes, ``counts`` nodes per beat."""
    if adjacency == "temporal_chain":
        return chain_edges(np.repeat(np.arange(counts.size), counts))
    node_ptr = np.concatenate([[0], np.cumsum(counts, dtype=np.int64)])
    build = dual_visibility_edges if adjacency == "dual_visibility" else upper_visibility_edges
    edges, edge_counts = build(t_u16, y_i16, node_ptr)
    return edges.astype(np.int64) + np.repeat(node_ptr[:-1], edge_counts)[None, :]


@dataclass(frozen=True)
class Beat:
    """One beat graph; ``start``, ``end`` and ``r_peak`` are exam samples, the rest is local."""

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
    node_features: tuple[str, ...]
    edge_attr_names: tuple[str, ...]
    representation: SubgraphRepresentationConfig

    def with_beats(self, beats: Sequence[Beat]) -> ExamTimeline:
        return replace(self, beats=tuple(beats))


def node_coords(h5: h5py.File, exam_idx: int) -> tuple[np.ndarray, np.ndarray]:
    """Stored integer ``(t_u16, y_i16)`` of every node of one exam."""
    n0, n1 = h5["exam_node_ptr"][exam_idx : exam_idx + 2]
    return (
        np.asarray(h5["node_t_sample"][n0:n1], dtype=np.uint16),
        np.asarray(h5["node_y_q"][n0:n1], dtype=np.int16),
    )


def load_timeline(
    h5: h5py.File, exam_idx: int, representation: SubgraphRepresentationConfig | None = None
) -> ExamTimeline:
    """One exam of a graph HDF5 file the caller has already validated."""
    representation = representation or SubgraphRepresentationConfig()
    g0, g1 = h5["exam_graph_ptr"][exam_idx : exam_idx + 2]
    b0, b1 = h5["exam_beat_ptr"][exam_idx : exam_idx + 2]
    graph_leads = h5.attrs["graph_leads"]
    present = active_lead_positions(int(h5["exam_lead_mask"][exam_idx]), len(graph_leads))
    polarities = h5["exam_lead_polarity"][exam_idx][present]
    boundaries = beat_boundary_types(int(b1 - b0))
    start, end, r_peak = (h5[k][b0:b1] for k in ("beat_start", "beat_end", "beat_rpeak"))
    t_u16, y_i16 = node_coords(h5, exam_idx)
    scale = np.float32(h5.attrs["amplitude_quant_scale"])
    node_ptr = np.concatenate([[0], np.cumsum(h5["graph_n_nodes"][g0:g1], dtype=np.int64)])

    beats: list[Beat] = []
    for lead, polarity in zip(graph_leads[present], polarities, strict=True):
        for b in range(int(b1 - b0)):
            a, z = node_ptr[len(beats)], node_ptr[len(beats) + 1]
            t, y = t_u16[a:z], y_i16[a:z]
            beats.append(
                Beat(
                    lead=int(lead),
                    index=b,
                    start=float(start[b]),
                    end=float(end[b]),
                    r_peak=float(r_peak[b]),
                    boundary=int(boundaries[b]),
                    polarity=int(polarity),
                    node_pos=t.astype(np.float64),
                    amp=y.astype(np.float32) / scale,
                    edge_index=stored_edges(representation.adjacency, t, y, np.array([t.size])),
                )
            )
    return ExamTimeline(
        beats=tuple(beats),
        fs=float(h5.attrs["sampling_rate"]),
        node_features=tuple(str(n) for n in h5.attrs["node_feature_names"]),
        edge_attr_names=tuple(str(n) for n in h5.attrs["edge_attr_names"]),
        representation=representation,
    )


def rr_features(r_peak: np.ndarray, same_lead: np.ndarray) -> dict[str, np.ndarray]:
    """Neighbour-dependent beat features; ``same_lead[i]`` links beats ``i`` and ``i + 1``."""
    rr = np.diff(r_peak)
    rr_prev, rr_next = np.zeros_like(r_peak), np.zeros_like(r_peak)
    rr_prev[1:] = np.where(same_lead, rr, 0.0)
    rr_next[:-1] = np.where(same_lead, rr, 0.0)
    has_prev, has_next = rr_prev > 0, rr_next > 0
    both = has_prev & has_next
    log_ratio = np.zeros_like(r_peak)
    log_ratio[both] = np.log(rr_next[both] / rr_prev[both])
    count = has_prev.astype(np.float64) + has_next
    mean_rr = (rr_prev + rr_next) / np.maximum(count, 1.0)
    return {
        "rr_prev": rr_prev,
        "rr_next": rr_next,
        "log_rr_ratio": log_ratio,
        "hr_local": np.where(count > 0, 60.0 / np.maximum(mean_rr, 1e-3) / 100.0, 0.0),
    }


def exam_inputs(timeline: ExamTimeline, device: torch.device | str = "cpu") -> dict[str, Any]:
    """Model arguments of ``timeline``, equal to the loader's for an unedited exam."""
    beats, fs = timeline.beats, timeline.fs
    counts = np.array([b.node_pos.size for b in beats], dtype=np.int64)
    beat_of_node = np.repeat(np.arange(len(beats)), counts)
    node_t = np.concatenate([(b.node_pos / fs).astype(np.float32) for b in beats])
    seconds = np.array([b.span / fs if b.span / fs > 1e-12 else 1.0 for b in beats], np.float32)
    columns = {
        "amplitude": np.concatenate([b.amp for b in beats]),
        "t_norm_beat": node_t / seconds[beat_of_node],
        "dt_consecutive": np.where(
            np.append(beat_of_node[1:] == beat_of_node[:-1], False),
            np.append(np.diff(node_t), 0.0),
            0.0,
        ),
    }
    x = np.stack([columns[n] for n in timeline.node_features], axis=1).astype(np.float32)
    first_node = np.cumsum(counts) - counts
    edge_index = np.concatenate(
        [b.edge_index + at for b, at in zip(beats, first_node, strict=True)], axis=1
    )
    if timeline.representation.edge_attributes == "zero":
        edge_attr = np.zeros((edge_index.shape[1], len(timeline.edge_attr_names)), dtype=np.float32)
    else:
        edge_attr = derive_edge_attrs(edge_index, node_t, x, list(timeline.edge_attr_names))

    lead = np.array([b.lead for b in beats], dtype=np.int64)
    r_peak = np.array([b.r_peak for b in beats]) / fs
    start = np.array([b.start for b in beats]) / fs
    end = np.array([b.end for b in beats]) / fs
    boundary = np.array([b.boundary for b in beats])
    original_nodes = np.array([b.end - b.start + 1 for b in beats])
    features = rr_features(r_peak, lead[1:] == lead[:-1]) | {
        "beat_span": end - start + 1.0 / fs,
        "t_center": r_peak / 10.0,
        "first": boundary == BoundaryType.FIRST,
        "last": boundary == BoundaryType.LAST,
        "only": boundary == BoundaryType.ONLY_BEAT,
        "rpeak_polarity": np.array([b.polarity for b in beats]),
        "log_original_nodes": np.log(np.maximum(original_nodes, 1.0)),
    }
    node_rpeak_t = node_t - np.repeat((r_peak - start).astype(np.float32), counts)
    arrays = {
        "x": x,
        "edge_index": edge_index.astype(np.int64),
        "edge_attr": edge_attr,
        "subgraph_node_batch": beat_of_node,
        "subgraph_lead": lead,
        "subgraph_exam": np.zeros(len(beats), dtype=np.int64),
        "node_rpeak_t": node_rpeak_t.astype(np.float32),
        "beat_feat": np.stack([features[n] for n in BEAT_FEATURE_NAMES], axis=1).astype(np.float32),
        "beat_rpeak_t": r_peak.astype(np.float32),
    }
    inputs: dict[str, Any] = {k: torch.from_numpy(v).to(device) for k, v in arrays.items()}
    return inputs | {"batch_size": 1}


def lead_groups(timeline: ExamTimeline) -> dict[int, list[int]]:
    """Beat positions of each lead, in timeline order."""
    groups: dict[int, list[int]] = {}
    for k, beat in enumerate(timeline.beats):
        groups.setdefault(beat.lead, []).append(k)
    return groups


def _rr_intervals_s(timeline: ExamTimeline) -> np.ndarray:
    parts = [
        np.diff(np.array([timeline.beats[k].r_peak for k in idx], dtype=np.float64))
        for idx in lead_groups(timeline).values()
    ]
    return np.concatenate(parts) / timeline.fs


def measured_heart_rate_bpm(timeline: ExamTimeline) -> float:
    """60 over the median R-R interval across leads; NaN without any R-R interval."""
    rr = _rr_intervals_s(timeline)
    return float(60.0 / np.median(rr)) if rr.size else float("nan")


def measured_rr_cv(timeline: ExamTimeline) -> float:
    """Coefficient of variation (population std over mean) of the R-R intervals across leads."""
    rr = _rr_intervals_s(timeline)
    return float(np.std(rr) / np.mean(rr)) if rr.size else float("nan")


def warp_beat(
    beat: Beat,
    knots: Sequence[float],
    new_knots: Sequence[float],
    *,
    adjacency: str,
    rebuild_edges: bool = True,
) -> Beat:
    """Piecewise-linear warp of node times, R peak and end; the beat itself if nothing moves."""
    old, new = [float(knots[0])], [float(new_knots[0])]
    for a, b in zip(knots[1:], new_knots[1:], strict=True):
        if a > old[-1]:
            old.append(float(a))
            new.append(float(b))
    if old == new:
        return beat
    if np.any(np.diff(new) <= 0):
        raise ValueError("the warp must be strictly increasing")
    node_pos = np.interp(beat.node_pos, old, new)
    edges = beat.edge_index
    if rebuild_edges and adjacency != "temporal_chain":
        dual = adjacency == "dual_visibility"
        edges = rebuild_visibility(node_pos, beat.amp.astype(np.float64), dual)
    return replace(
        beat,
        node_pos=node_pos,
        r_peak=beat.start + float(np.interp(beat.r_local, old, new)),
        end=beat.start + float(new[-1]),
        edge_index=edges,
    )


def lay_out(beats: Sequence[Beat], slots: Sequence[Beat], gap_scale: float = 1.0) -> list[Beat]:
    """Place edited beats end to end on the exam clock, lead by lead."""
    out: list[Beat] = []
    for k, (beat, slot) in enumerate(zip(beats, slots, strict=True)):
        start = slot.start
        if k > 0 and slots[k - 1].lead == slot.lead:
            start = out[-1].end + (slot.start - slots[k - 1].end) * gap_scale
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


@dataclass(frozen=True)
class Edit:
    """An edited exam; ``n_asked`` counts the beats a per-beat edit was meant to change."""

    timeline: ExamTimeline
    n_asked: int | None = None
    n_unchanged: int = 0
    target_reached: bool = True

    @property
    def unchanged_fraction(self) -> float | None:
        if self.n_asked is None:
            return None
        return self.n_unchanged / self.n_asked if self.n_asked else 1.0

    @property
    def feasible(self) -> bool:
        """At most 10% of the asked beats were left unedited and the target was reached."""
        fraction = self.unchanged_fraction
        if fraction is None:
            return True
        return (
            bool(self.n_asked) and fraction <= FEASIBLE_UNCHANGED_FRACTION and self.target_reached
        )


def equalize_rr(timeline: ExamTimeline) -> ExamTimeline:
    """Put each lead's R peaks on a grid at the median R-R, keeping the gaps between beats.

    Every R-R is split at one post-R fraction, the median of the stored ones; the pre-R and
    post-R parts of each beat are scaled linearly.
    """
    rr = _rr_intervals_s(timeline)
    if rr.size == 0:
        return timeline
    med = float(np.median(rr)) * timeline.fs
    groups = [[timeline.beats[k] for k in idx] for idx in lead_groups(timeline).values()]
    alpha = float(
        np.median(
            [(a.end - a.r_peak) / (b.r_peak - a.r_peak) for g in groups for a, b in pairwise(g)]
        )
    )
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
            warped = warp_beat(
                beat,
                [0.0, pre[j], beat.span],
                [0.0, new_pre[j], new_pre[j] + new_post[j]],
                adjacency=timeline.representation.adjacency,
            )
            r = lead[0].r_peak + j * med
            out.append(replace(warped, start=r - new_pre[j], r_peak=r, end=r + new_post[j]))
    return timeline.with_beats(out)


def uniform_rate(timeline: ExamTimeline, target_bpm: float) -> ExamTimeline:
    """Set the heart rate to ``target_bpm`` by scaling every beat and gap, PR, QRS and QT too."""
    hr = measured_heart_rate_bpm(timeline)
    if not np.isfinite(hr):
        raise ValueError("uniform_rate needs at least one R-R interval")
    scale = 1.0 / (target_bpm / hr)
    scaled = [
        warp_beat(
            b,
            [0.0, b.span],
            [0.0, b.span * scale],
            adjacency=timeline.representation.adjacency,
            rebuild_edges=False,
        )
        for b in timeline.beats
    ]
    return timeline.with_beats(lay_out(scaled, timeline.beats, gap_scale=scale))


def shuffled_beats(timeline: ExamTimeline, rng: np.random.Generator) -> ExamTimeline:
    """Interior beats in a random order, one permutation shared by leads with the same beats."""
    inner = [
        [k for k in idx if timeline.beats[k].boundary == BoundaryType.MIDDLE]
        for idx in lead_groups(timeline).values()
    ]
    indices = [[timeline.beats[k].index for k in ks] for ks in inner]
    shared = None
    if all(ix == indices[0] for ix in indices):
        shared = rng.permutation(len(indices[0]))
    beats = list(timeline.beats)
    for ks in inner:
        order = shared if shared is not None else rng.permutation(len(ks))
        for k, src in zip(ks, order.tolist(), strict=True):
            beats[k] = timeline.beats[ks[src]]
    return timeline.with_beats(lay_out(beats, timeline.beats))


def template_beats(timeline: ExamTimeline, *, keep_rr: bool = False) -> ExamTimeline:
    """Every interior beat of a lead replaced by the lead's median-span interior beat.

    With ``keep_rr`` each copy is warped onto the replaced beat's R peak and span, so the
    R-R sequence is kept; without it every interior beat has the template span.
    """
    beats = list(timeline.beats)
    for idx in lead_groups(timeline).values():
        inner = [k for k in idx if timeline.beats[k].boundary == BoundaryType.MIDDLE]
        if not inner:
            continue
        med = float(np.median([timeline.beats[k].span for k in inner]))
        template = timeline.beats[min(inner, key=lambda k: abs(timeline.beats[k].span - med))]
        for k in inner:
            beat = timeline.beats[k]
            beats[k] = template
            if keep_rr:
                beats[k] = warp_beat(
                    template,
                    [0.0, template.r_local, template.span],
                    [0.0, beat.r_local, beat.span],
                    adjacency=timeline.representation.adjacency,
                )
    return timeline.with_beats(lay_out(beats, timeline.beats))


def _ordered(marks: np.ndarray, span: float) -> bool:
    """Finite landmarks are non-decreasing and inside the beat."""
    finite = marks[np.isfinite(marks)]
    return finite.size == 0 or bool(
        np.all(np.diff(finite) >= 0) and finite[0] >= 0 and finite[-1] <= span
    )


def _landmark(marks: np.ndarray, column: int, span: float, lo: float, hi: float) -> float | None:
    """Landmark ``column`` of an ordered beat if it lies in ``(lo, hi)``."""
    if not _ordered(marks, span):
        return None
    value = float(marks[column])
    return value if lo < value < hi else None


def interval_preserving_rate(
    timeline: ExamTimeline, landmarks: np.ndarray, target_bpm: float
) -> Edit:
    """Set every interior R-R interval to ``60 / target_bpm`` through diastole only.

    ``landmarks`` ``[S, 5]`` are beat-local samples (:data:`LANDMARK_NAMES`, NaN if missing).
    Beats of one index share a target span and R offset, so leads stay synchronised. P onset to
    T offset moves rigidly. The first and last beats adjust the diastole facing the interior.
    """
    target_rr = timeline.fs * 60.0 / float(target_bpm)
    floor = MIN_REST_S * timeline.fs
    adjacency = timeline.representation.adjacency
    before: dict[int, Beat] = {}
    gap_after: dict[int, float] = {}
    by_index: dict[int, list[int]] = {}
    for idx in lead_groups(timeline).values():
        for k in idx:
            by_index.setdefault(timeline.beats[k].index, []).append(k)
        for a, b in pairwise(idx):
            before[b] = timeline.beats[a]
            gap_after[a] = timeline.beats[b].start - timeline.beats[a].end

    def p_and_t(k: int) -> tuple[float | None, float | None]:
        beat = timeline.beats[k]
        return (
            _landmark(landmarks[k], 0, beat.span, 0.0, beat.r_local),
            _landmark(landmarks[k], 4, beat.span, beat.r_local, beat.span),
        )

    r_fractions: list[float] = []
    for k, beat in enumerate(timeline.beats):
        p_on, t_off = p_and_t(k)
        if beat.boundary != BoundaryType.MIDDLE or p_on is None or t_off is None:
            continue
        new_span = target_rr - gap_after.get(k, 0.0)
        core_pre, core_post = beat.r_local - p_on, t_off - beat.r_local
        new_rest = new_span - (core_pre + core_post)
        if new_span > 0.0 and new_rest > 0.0:
            old_rest = beat.span - (core_pre + core_post)
            pre_share = p_on / old_rest if old_rest > 0.0 else 0.5
            r_fractions.append((core_pre + pre_share * new_rest) / new_span)
    r_fraction = float(np.median(r_fractions)) if r_fractions else 0.5

    def interior(k: int) -> Beat | None:
        beat = timeline.beats[k]
        p_on, t_off = p_and_t(k)
        if p_on is None or t_off is None:
            return None
        new_span = target_rr - gap_after.get(k, 0.0)
        new_r = r_fraction * new_span
        core_post = t_off - beat.r_local
        old_post = beat.span - t_off
        new_pre = new_r - (beat.r_local - p_on)
        new_post = (new_span - new_r) - core_post
        if (
            new_span <= 0.0
            or new_pre < min(floor / 2, p_on)
            or new_post < min(floor / 2, old_post)
            or new_pre + new_post < min(floor, p_on + old_post)
        ):
            return None
        return warp_beat(
            beat,
            [0.0, p_on, beat.r_local, t_off, beat.span],
            [0.0, new_pre, new_r, new_r + core_post, new_span],
            adjacency=adjacency,
        )

    def first(k: int) -> Beat | None:
        beat = timeline.beats[k]
        t_off = p_and_t(k)[1]
        if beat.boundary != BoundaryType.FIRST or k not in gap_after or t_off is None:
            return None
        post = (1.0 - r_fraction) * (target_rr - gap_after[k])
        if post - (t_off - beat.r_local) < min(floor / 2, beat.span - t_off):
            return None
        return warp_beat(
            beat, [0.0, t_off, beat.span], [0.0, t_off, beat.r_local + post], adjacency=adjacency
        )

    def last(k: int) -> Beat | None:
        beat = timeline.beats[k]
        p_on = p_and_t(k)[0]
        if beat.boundary != BoundaryType.LAST or k not in before or p_on is None:
            return None
        pre = r_fraction * (target_rr - (beat.start - before[k].end))
        new_pre = pre - (beat.r_local - p_on)
        if new_pre < min(floor / 2, p_on):
            return None
        return warp_beat(
            beat,
            [0.0, p_on, beat.r_local, beat.span],
            [0.0, new_pre, pre, pre + (beat.span - beat.r_local)],
            adjacency=adjacency,
        )

    beats = list(timeline.beats)

    def apply(ks: list[int], edit: Callable[[int], Beat | None]) -> bool:
        warped: dict[int, Beat] = {}
        for k in ks:
            if (beat := edit(k)) is None:
                return False
            warped[k] = beat
        for k, beat in warped.items():
            beats[k] = beat
        return True

    indices = sorted(by_index)
    edited: set[int] = set()
    n_asked = n_unchanged = 0
    for index in indices:
        ks = by_index[index]
        if any(timeline.beats[k].boundary != BoundaryType.MIDDLE for k in ks):
            continue
        n_asked += len(ks)
        if apply(ks, interior):
            edited.add(index)
        else:
            n_unchanged += len(ks)
    if len(indices) >= 3:
        if indices[1] in edited:
            apply(by_index[indices[0]], first)
        if indices[-2] in edited:
            apply(by_index[indices[-1]], last)

    out = timeline.with_beats(lay_out(beats, timeline.beats))
    reached = abs(measured_heart_rate_bpm(out) - target_bpm) <= max(2.0, 0.05 * target_bpm)
    return Edit(out, n_asked, n_unchanged, bool(reached))


def _fixed_hr_knots(
    beat: Beat, segment: str, factor: float, marks: np.ndarray | None, fs: float
) -> tuple[list[float], list[float]] | None:
    """Warp knots that scale ``segment`` and absorb the change into diastole, or ``None``."""
    span, r, floor = beat.span, beat.r_local, MIN_REST_S * fs
    if marks is None:
        window = REGION_WINDOWS[segment]
        lo, hi = r + window[0] * fs, r + window[1] * fs
    else:
        if not _ordered(marks, span):
            return None
        a, b = _SEGMENT_LANDMARKS[segment]
        lo, hi = float(marks[a]), float(marks[b])
    if not 0.0 < lo < hi < span:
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
    left, right = (r - lo) * (factor - 1.0), (hi - r) * (factor - 1.0)
    if marks is None:
        if not (fits(lo, lo - left) and fits(span - hi, span - hi - right)):
            return None
        return [0.0, lo, r, hi, span], [0.0, lo - left, r, hi + right, span]
    p_on, t_off = float(marks[0]), float(marks[4])
    if not (0.0 < p_on < lo and hi < t_off < span):
        return None
    if not (fits(p_on, p_on - left) and fits(span - t_off, span - t_off - right)):
        return None
    return (
        [0.0, p_on, lo, r, hi, t_off, span],
        [0.0, p_on - left, lo - left, r, hi + right, t_off + right, span],
    )


def scale_segment_fixed_hr(
    timeline: ExamTimeline, segment: str, factor: float, *, landmarks: np.ndarray | None = None
) -> Edit:
    """Scale PR, QRS or T of every interior beat with its start, R peak and end fixed.

    The segment comes from ``landmarks`` ``[S, 5]``, or from the fixed window without them.
    With landmarks, scaling QRS needs P onset and T offset so PR and T move rigidly.
    """
    beats = list(timeline.beats)
    n_asked = n_unchanged = 0
    for k, beat in enumerate(timeline.beats):
        if beat.boundary != BoundaryType.MIDDLE:
            continue
        n_asked += 1
        marks = None if landmarks is None else landmarks[k]
        knots = _fixed_hr_knots(beat, segment, factor, marks, timeline.fs)
        if knots is None:
            n_unchanged += 1
            continue
        warped = warp_beat(beat, *knots, adjacency=timeline.representation.adjacency)
        if warped is not beat:
            beats[k] = replace(warped, r_peak=beat.r_peak, end=beat.end)
    return Edit(timeline.with_beats(beats), n_asked, n_unchanged)
