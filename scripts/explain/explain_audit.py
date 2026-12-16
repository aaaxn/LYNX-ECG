"""Timing, lead, regional and within-beat evidence for all six CODE-6 classes.

Runs on LYNX v2 and LYNX v3 models (axial beat/lead transformer and class-query pool). Every
edit acts on the exam timeline (:mod:`explain.timeline`), and the model inputs
come from the edited timeline through the rules of the dataset build and the
loader. Items that do not depend on the model are built once per exam and scored
by every checkpoint of ``--runs``.

Blocks:

- ``descriptors``: heart rate and R-R irregularity from the stored R peaks, and
  the median PR, QRS and QT of the Prominence delineation. No model input.
- ``interventions``: beat-sequence edits (``shuffled``, ``template``,
  ``template_rr``, ``rr_regularized``, ``rr_irregularized``) and the uniform rate
  sweep ``rate_<bpm>``. Each edit is also scored with only the beat graphs edited
  (``graph_only``: the beat features and R-peak times of the stored exam) and
  with only the beat features and R-peak times edited (``timing_only``). The
  uniform rate sweep is also scored with the build's gap rule applied
  (``gap_rule:rate_<bpm>``). ``rr_irregularized`` draws its R-R ratios from the
  AF-positive val exams of ``--donor-dataset``.
- ``diastolic``: the interval-preserving rate change (P onset to T offset kept),
  with the same three versions. A target counts as infeasible when more than
  ``MAX_UNCHANGED_FRACTION`` of the interior beats keep their shape.
- ``leads``: exact Shapley values of the present leads for every class logit
  (:mod:`explain.lead_game`), next to the class-query attention weights.
- ``units``: the 64 ReLU units of the class-query pool per class; a class logit
  is the class bias plus the sum of unit times class weight.
- ``regions``: the eight-state PR-QRS-T deletion game under the two availability
  rules, and for each single region two same-size node deletions (a run of
  consecutive nodes outside the region, and nodes drawn at random from the beat) and
  a readout-only removal (the region's nodes stay in the graph and leave only the
  windowed pools of the regional readout).
- ``segments``: the duration of the delineated PR or QRS set to a target with the
  R-R intervals kept, with the beat's nodes and edges kept (``fixed``) or with the
  build's gap rule and visibility graph applied again (``rebuild``); duration
  factors for PR, QRS and the T decoy; and amplitude factors per region.
- ``chords``: deletion of the visibility edges that skip nodes (chords) from PR
  to QRS, inside QRS, and from QRS to T (decoy), each with a count-matched random
  chord deletion, and of all chords.
- ``grafts``: one region of every beat replaced by a donor exam's template beat of
  the same lead (:func:`explain.beat_edits.graft_region`). Exams with no label
  (normal) get the PR region of a 1dAVb-positive donor and the QRS of an RBBB- or
  LBBB-positive donor (all leads, V1-V2, lateral or inferior leads only), the
  donor's T region as the decoy, and a normal donor's PR, QRS and T (the graft
  control). Positive exams get the normal donor's region. AF-positive exams get the
  PR region (the window before the QRS) and, as the location control, the T region
  of a normal donor and of another AF-positive donor, each as one template in every
  beat (``template``) or as the donor's beats in turn (``beats``), with their R-R
  kept; and the normal PR template with the R-R regularized. Donors are paired by
  rank, so each donor serves several recipients.
- ``pwave``: PR set to a target by moving the P wave earlier into the previous
  beat's diastole with the beat cuts kept (``across``,
  :func:`explain.beat_edits.pr_across_beats`), so a P onset that passes the cut
  lands in the previous beat graph; and the same PR inside each beat (``within``,
  the ``segments`` rebuild, where a beat without room keeps its shape).
- ``ruler``: PR and QRS edits on the landmarks of an external median-beat ruler
  (``--ruler-csv``), placed on each beat from the nearest record R peak, all with
  the gap rule and the visibility graph rebuilt. PR set to a target by moving the P
  wave as a block (``pshift``, :func:`explain.beat_edits.p_shift`) or by the
  linear warp of P onset to QRS onset (``prwarp``); QRS set to a target, scaled by a
  factor, or scaled in amplitude; and deletion of the Prominence QRS nodes, of the
  ruler QRS nodes, and of the terminal nodes between the two QRS offsets, with a
  same-size contiguous control for the terminal nodes.
- ``interactions``: Shapley interaction index of every lead pair and of every pair
  of lead territories (``TERRITORIES``) for every class, on the logit and the
  probability scale, from the exact lead game (:func:`explain.lead_game.lead_interactions`),
  and on the logit scale its terms by the size of the subset the pair joins; with
  ``--ood-dir``, the distance of the lead states of each subset size from the
  validation exams over that of the full exam.
- ``morphology``: in RBBB-positive exams (V1-V2) and LBBB-positive exams (lateral
  leads), the extrema inside the ruler QRS that a persistence simplification at
  ``MORPHOLOGY_TAUS`` removes (a notch or a secondary peak, never the main peak or
  the window ends) replaced by the straight line between their neighbours
  (:func:`explain.beat_edits.collapse_extrema`), with the gap rule and the
  visibility graph rebuilt. Controls: as many other QRS nodes of the same beats
  removed the same way, the same simplification in the inferior leads, and in the
  Prominence T window of the same leads. The meta counts the edited-lead beats with
  two maxima inside the ruler QRS before and after the notch edit.
- ``prrate``: in 1dAVb-negative exams, the ruler PR set by moving the P wave as a
  block at the stored rate and after the interval-preserving rate change to
  ``PR_RATE_BPM``; at the stored rate also with the edit in the limb leads only,
  and the decoy that moves the T wave by the same displacement as the P wave (earlier
  when the PR grows, into the ST segment; :func:`explain.beat_edits.t_shift`); the
  time after the T wave, up to the beat cut, is too short to move it later instead.
- ``sinus``: the nodes inside the ruler P window replaced by the straight line
  between its ends (gap rule and visibility graph rebuilt), and the same in the
  Prominence T window as the control, in SB- and ST-positive exams and in
  SB-negative and ST-negative exams after the uniform rate change (gap rule) to
  ``SINUS_RATE_BPM``.

The report copies the checkpoint's val-tuned per-class thresholds. With
``--random-weights`` every model is replaced by a copy with freshly initialized
weights (seed = run seed); its report has no thresholds.
"""

from __future__ import annotations

import argparse
import json
from bisect import bisect_left
from collections.abc import Callable
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torch_geometric.data import Batch

from cli.run_arguments import SeedPathArgument, seed_path_type
from dataset.beats import BoundaryType
from dataset.schema import decode_vlen_str
from explain import beat_edits as edits
from explain.chords import CHORD_SETS, chord_sets, node_regions
from explain.coalition import EIGHT_STATE_ORDER, EIGHT_STATE_REGIONS, exact_regional_shapley
from explain.common_support import AvailabilityRule, prominence_intervals_for_exam
from explain.controls import (
    ReadoutDrop,
    contiguous_outside_nodes,
    random_weight_model,
    size_matched_random_nodes,
)
from explain.delineation_workflow import load_delineation_qc_report
from explain.lead_game import exact_lead_shapley, lead_interactions, lead_tokens
from explain.occlusion import EmptyExamError, delete_nodes_with_cascade
from explain.ood import LeadTokenReference
from explain.region_intervention import graph_local_region_masks
from explain.timeline import ExamTimeline, TimelineSource, to_data
from models.hier_model import LynxECGModel
from training.checkpoint import require_checkpoint_thresholds
from training.dataset import HierData
from training.inference import batch_to_forward_kwargs, load_checkpoint_and_dataset, resolve_device
from training.splits import read_split_file

BLOCKS = (
    "descriptors",
    "interventions",
    "diastolic",
    "leads",
    "units",
    "regions",
    "segments",
    "chords",
    "grafts",
    "pwave",
    "ruler",
    "interactions",
    "morphology",
    "prrate",
    "sinus",
)
RULER_BLOCKS = {"ruler", "morphology", "prrate", "sinus"}
RATE_TARGETS_BPM = tuple(range(30, 185, 5))
DIASTOLIC_TARGETS_BPM = tuple(range(40, 155, 5))
PR_TARGETS_MS = tuple(range(60, 380, 20))
PR_CROSS_TARGETS_MS = (120, 160, 200, 240, 280, 320, 360, 400)
QRS_TARGETS_MS = tuple(range(60, 210, 10))
DURATION_FACTORS = (0.5, 0.75, 1.25, 1.5, 2.0)
AMPLITUDE_FACTORS = (0.0, 0.5, -1.0)
RULER_QRS_FACTORS = (0.5, 0.75)
MAX_UNCHANGED_FRACTION = 0.10
N_SHUFFLES = 5
N_IRREGULAR_DRAWS = 5
REGIONS = ("pr", "qrs", "t")
GRAFT_CLASSES = {"1dAVb": "pr", "RBBB": "qrs", "LBBB": "qrs"}
GRAFT_LEADS = {
    "all": None,
    "v1v2": (6, 7),
    "lateral": (0, 4, 10, 11),
    "inferior": (1, 2, 5),
}
TERRITORIES = {
    "septal": [6, 7],
    "lateral": [0, 4, 10, 11],
    "inferior": [1, 2, 5],
    "rest": [3, 8, 9],
}
MORPHOLOGY_LEADS = {"RBBB": GRAFT_LEADS["v1v2"], "LBBB": GRAFT_LEADS["lateral"]}
MORPHOLOGY_TAUS = (0.25, 0.5, 1.0)
PR_RATE_BPM = (60, 80, 100)
LIMB_LEADS = (0, 1, 2, 3, 4, 5)
SINUS_RATE_BPM = {"SB": 45, "ST": 115}


def rhythm_descriptors(timeline: ExamTimeline) -> dict:
    """Heart rate and R-R irregularity from the stored R peaks.

    R-R intervals use only consecutive beat indices. Each lead gives one value;
    the exam value is the median across leads.
    """
    hr, cv, rmssd = [], [], []
    groups = edits.lead_groups(timeline)
    for idx in groups.values():
        rp = np.array([timeline.beats[k].r_peak for k in idx])
        bi = np.array([timeline.beats[k].index for k in idx])
        consecutive = np.diff(bi) == 1
        rr = (np.diff(rp) / timeline.fs)[consecutive]
        if rr.size < 2:
            continue
        hr.append(60.0 / float(np.median(rr)))
        cv.append(float(np.std(rr) / np.mean(rr)))
        succ = np.diff(rr)[consecutive[1:] & consecutive[:-1]] if rr.size > 2 else np.array([])
        if succ.size:
            rmssd.append(float(np.sqrt(np.mean(succ**2)) / np.mean(rr)))
    return {
        "hr_bpm": float(np.median(hr)) if hr else None,
        "rr_cv": float(np.median(cv)) if cv else None,
        "rr_nrmssd": float(np.median(rmssd)) if rmssd else None,
        "n_rhythm_leads": len(hr),
    }


def graft_items(
    timeline: ExamTimeline,
    marks: np.ndarray,
    labels: np.ndarray,
    rank: dict[str, int],
    pools: dict[str, list[int]],
    donor_of: Callable[[int], tuple[ExamTimeline, np.ndarray]],
    classes: list[str],
) -> tuple[dict, dict]:
    """Graft items of one recipient exam; see the ``grafts`` block."""
    items: dict[str, HierData] = {}
    meta: dict[str, Any] = {}

    def add(name: str, donor_exam: int, region: str, leads=None, then=None, per_beat=False) -> None:
        tl, dm = donor_of(donor_exam)
        donor = edits.graft_donor(tl, dm, region, per_beat=per_beat)
        res = edits.graft_region(timeline, marks, donor, leads)
        out = res.timeline if then is None else then(res.timeline)
        items[name] = to_data(out)
        ms = [d * 1000.0 / tl.fs for d in donor.duration.values()]
        meta[name] = {
            "donor": donor_exam,
            "donor_ms": float(np.median(ms)) if ms else None,
            "unchanged_fraction": res.unchanged_fraction,
            "donor_leads": len(donor.pos),
        }

    def conduction(prefix: str, donor: int, region: str) -> None:
        if region == "pr":
            add(f"{prefix}:pr", donor, "pr")
        else:
            for lead_set, leads in GRAFT_LEADS.items():
                add(f"{prefix}:qrs:{lead_set}", donor, "qrs", leads)
        add(f"{prefix}:t", donor, "t")

    normals = pools["normal"]
    if not labels.any():
        i = rank["normal"]
        for name, region in GRAFT_CLASSES.items():
            donors = pools[name]
            conduction(f"{name}:in", donors[i % len(donors)], region)
        d = normals[(i + 1) % len(normals)]
        for region in REGIONS:
            add(f"normal:{region}", d, region)
    for name, region in GRAFT_CLASSES.items():
        if labels[classes.index(name)]:
            conduction(f"{name}:out", normals[rank[name] % len(normals)], region)
    if labels[classes.index("AF")]:
        d = normals[rank["AF"] % len(normals)]
        afs = pools["AF"]
        donors = {"normal": d, "af": afs[(rank["AF"] + 1) % len(afs)]}
        for donor_name, donor_exam in donors.items():
            for mode in ("template", "beats"):
                for region in ("pr", "t"):
                    add(
                        f"AF:{region}:{donor_name}:{mode}",
                        donor_exam,
                        region,
                        per_beat=mode == "beats",
                    )
        add("AF:pr:normal:template+rr_regularized", d, "pr", then=edits.rr_regularized)
    return items, meta


def interval_descriptors(marks: np.ndarray, fs: float) -> dict:
    """Median PR, QRS and QT (ms) over the beats where delineation gave both ends."""
    out = {}
    for name, (a, b) in {"pr_ms": (0, 1), "qrs_ms": (1, 2), "qt_ms": (1, 4)}.items():
        d = (marks[:, b] - marks[:, a]) * 1000.0 / fs
        d = d[np.isfinite(d) & (d > 0)]
        out[name] = float(np.median(d)) if d.size else None
    return out


def mixed(graph: HierData, timing: HierData) -> HierData:
    """``graph``'s beat graphs with ``timing``'s beat features and R-peak times."""
    out = graph.clone()
    out.beat_feat = timing.beat_feat
    out.beat_rpeak_t = timing.beat_rpeak_t
    return out


def three_ways(intact: HierData, edited: HierData, name: str) -> dict[str, HierData]:
    return {
        name: edited,
        f"graph_only:{name}": mixed(edited, intact),
        f"timing_only:{name}": mixed(intact, edited),
    }


def af_donor_ratios(donor_dataset: Path, split_file: Path) -> np.ndarray:
    """Interior beat span over its lead's median, over the AF-positive validation exams
    of the training dataset (never the dataset under audit)."""
    val = set(read_split_file(split_file).val_ids.tolist())
    ratios: list[float] = []
    with h5py.File(donor_dataset, "r") as h5:
        af = [str(n) for n in h5.attrs["exam_label_names"]].index("AF")
        labels = h5["exam_labels"][:, af]
        ids = h5["exam_id"]
        graph_exam = h5["graph_exam_index"]
        for e in np.flatnonzero(labels == 1):
            if decode_vlen_str(ids[e]) not in val:
                continue
            lo, hi = _graph_range(graph_exam, int(e))
            lead = h5["graph_lead"][lo:hi]
            span = h5["graph_end_sample"][lo:hi] - h5["graph_start_sample"][lo:hi]
            middle = h5["graph_boundary_type"][lo:hi] == BoundaryType.MIDDLE
            for value in np.unique(lead):
                spans = span[(lead == value) & middle].astype(np.float64)
                if spans.size >= 3:
                    ratios.extend((spans / np.median(spans)).tolist())
    return np.asarray(ratios)


def _graph_range(graph_exam: h5py.Dataset, exam: int) -> tuple[int, int]:
    """First and one-past-last graph of ``exam`` in a sorted on-disk index."""
    return bisect_left(graph_exam, exam, key=int), bisect_left(graph_exam, exam + 1, key=int)


def as_inputs(item: HierData) -> dict[str, Any]:
    return batch_to_forward_kwargs(Batch.from_data_list([item]))


def from_inputs(inputs: dict[str, Any], labels: torch.Tensor) -> HierData:
    keys = [
        "x",
        "edge_index",
        "edge_attr",
        "subgraph_node_batch",
        "super_edge_index",
        "super_edge_step",
        "subgraph_lead",
        "subgraph_exam",
        "subgraph_beat",
        "node_rpeak_t",
        "beat_feat",
        "beat_rpeak_t",
    ]
    return HierData(**{k: inputs[k] for k in keys}, y=labels)


def _delete(inputs: dict[str, Any], mask: torch.Tensor, labels: torch.Tensor) -> HierData:
    return from_inputs(delete_nodes_with_cascade(inputs, mask).inputs, labels)


def region_items(
    timeline: ExamTimeline, records: list, intact: HierData, exam: int
) -> tuple[dict, dict]:
    """Deletion items of the eight-state game (both availability rules), the
    size-matched random deletions and the readout-only removals."""
    fs = timeline.fs
    inputs = as_inputs(intact)
    node_t = torch.from_numpy(np.concatenate([b.node_pos / fs for b in timeline.beats])).float()
    beat_r = torch.tensor([b.r_local / fs for b in timeline.beats], dtype=torch.float32)
    graphs = tuple(r.graph_idx for r in sorted(records, key=lambda r: r.graph_idx))
    items: dict[str, HierData] = {}
    meta: dict[str, Any] = {}
    generator = torch.Generator().manual_seed(exam)
    meta["beat_complete_units"] = int(sum(r.complete for r in records))
    meta["n_units"] = len(timeline.beats)
    for rule in (AvailabilityRule.BEAT_COMPLETE, AvailabilityRule.PER_REGION):
        intervals = prominence_intervals_for_exam(
            records,
            graph_indices=graphs,
            beat_r_peak_t=beat_r,
            sampling_rate=int(fs),
            availability_rule=rule,
        )
        masks = graph_local_region_masks(node_t, inputs["subgraph_node_batch"], intervals)
        meta[f"{rule}:region_nodes"] = [int(m.sum()) for m in (masks.pr, masks.qrs, masks.t)]
        meta[f"{rule}:available_units"] = intervals.available.sum(0).tolist()
        for state in EIGHT_STATE_ORDER[1:]:
            remove = masks.for_coalition(set(EIGHT_STATE_REGIONS[state]))
            try:
                items[f"{rule}:{state}"] = _delete(inputs, remove, intact.y)
            except EmptyExamError:
                continue
        if rule is not AvailabilityRule.BEAT_COMPLETE:
            continue
        for name, mask in zip(REGIONS, (masks.pr, masks.qrs, masks.t), strict=True):
            if not bool(mask.any()):
                continue
            random = size_matched_random_nodes(mask, inputs["subgraph_node_batch"], generator)
            items[f"random:{name}"] = _delete(inputs, random, intact.y)
            window = contiguous_outside_nodes(mask, inputs["subgraph_node_batch"], generator)
            items[f"contiguous:{name}"] = _delete(inputs, window, intact.y)
            meta[f"contiguous:{name}:nodes"] = int(window.sum())
            readout = intact.clone()
            readout.readout_drop = mask
            items[f"readout_only:{name}"] = readout
            items[f"interpolated:{name}"] = to_data(edits.interpolate_nodes(timeline, mask.numpy()))
            meta[f"random:{name}:nodes"] = int(random.sum())
    return items, meta


def chord_items(
    timeline: ExamTimeline, marks: np.ndarray, intact: HierData, exam: int
) -> tuple[dict, dict]:
    sets, sets_random, all_chords = chord_sets(
        timeline, node_regions(timeline, marks), np.random.default_rng(exam)
    )
    items: dict[str, HierData] = {}
    meta: dict[str, Any] = {}

    def without(edges: np.ndarray) -> HierData:
        keep = torch.ones(intact.edge_index.shape[1], dtype=torch.bool)
        keep[torch.from_numpy(edges)] = False
        out = intact.clone()
        out.edge_index = intact.edge_index[:, keep]
        out.edge_attr = intact.edge_attr[keep]
        return out

    for name in CHORD_SETS:
        target, random = sets[name], sets_random[name]
        meta[f"{name}:edges"] = int(target.size)
        meta[f"{name}:random_edges"] = int(random.size)
        if target.size:
            items[name] = without(target)
            items[f"random:{name}"] = without(random)
    meta["all:edges"] = int(all_chords.size)
    meta["edges"] = int(intact.edge_index.shape[1])
    items["all_chords"] = without(all_chords)
    return items, meta


def edge_change(before: ExamTimeline, after: ExamTimeline) -> dict:
    """Inserted nodes and changed visibility edges between two timelines with the
    same beats, where ``after`` only adds nodes (the gap rule)."""
    inserted = removed = added = changed_beats = 0
    for b0, b1 in zip(before.beats, after.beats, strict=True):
        if b1.node_pos.size == b0.node_pos.size and np.array_equal(b0.edge_index, b1.edge_index):
            continue
        changed_beats += 1
        new_index = np.searchsorted(b1.node_pos, b0.node_pos)
        old = {(int(new_index[s]), int(new_index[d])) for s, d in b0.edge_index.T}
        new = {(int(s), int(d)) for s, d in b1.edge_index.T}
        inserted += b1.node_pos.size - b0.node_pos.size
        removed += len(old - new)
        added += len(new - old)
    return {
        "inserted_nodes": inserted,
        "removed_edges": removed,
        "added_edges": added,
        "changed_beats": changed_beats,
    }


def segment_items(timeline: ExamTimeline, marks: np.ndarray) -> tuple[dict, dict]:
    fs = timeline.fs
    items: dict[str, HierData] = {}
    meta: dict[str, Any] = {}
    sweeps = {"pr": PR_TARGETS_MS, "qrs": QRS_TARGETS_MS}
    for region, targets in sweeps.items():
        for ms in targets:
            target = ms * fs / 1000.0
            fixed = edits.segment_duration(timeline, marks, region, target, rebuild=False)
            rebuilt = edits.segment_duration(timeline, marks, region, target, rebuild=True)
            items[f"{region}_ms_{ms}:fixed"] = to_data(fixed.timeline)
            items[f"{region}_ms_{ms}:rebuild"] = to_data(rebuilt.timeline)
            meta[f"{region}_ms_{ms}"] = {
                "unchanged_fraction": fixed.unchanged_fraction,
                **edge_change(fixed.timeline, rebuilt.timeline),
            }
    edited_beats = {}
    for region in REGIONS:
        lo, hi = edits.REGION_BOUNDS[region]
        edited_beats[region] = int(np.sum(np.isfinite(marks[:, lo]) & np.isfinite(marks[:, hi])))
        own = marks[:, hi] - marks[:, lo]
        for f in DURATION_FACTORS:
            res = edits.segment_duration(timeline, marks, region, own * f, rebuild=False)
            items[f"{region}_x{f}:fixed"] = to_data(res.timeline)
            meta[f"{region}_x{f}"] = {"unchanged_fraction": res.unchanged_fraction}
        for f in AMPLITUDE_FACTORS:
            items[f"{region}_amp{f}"] = to_data(
                edits.segment_amplitude(timeline, marks, region, f).timeline
            )
    meta["edited_beats"] = edited_beats
    meta["beats"] = len(timeline.beats)
    return items, meta


def ruler_items(
    timeline: ExamTimeline, marks: np.ndarray, ruler: dict, intact: HierData, exam: int
) -> tuple[dict, dict]:
    """PR and QRS edits on the ruler's landmarks (``--ruler-csv``), all rebuilt with the
    build's gap rule and visibility graph, and the QRS deletions that compare the
    ruler's QRS with the Prominence QRS."""
    fs = timeline.fs
    rmarks, p_off = ruler_marks(timeline, marks, ruler)
    items: dict[str, HierData] = {}
    meta: dict[str, Any] = {
        "aligned_beats": int(np.isfinite(rmarks[:, 1]).sum()),
        "beats": len(rmarks),
        "p_beats": int(np.isfinite(np.c_[rmarks[:, 0], p_off]).all(1).sum()),
        **ruler["quality"],
    }

    def add(name: str, result: edits.EditResult) -> None:
        items[name] = to_data(result.timeline)
        meta[name] = result.unchanged_fraction

    for ms in PR_TARGETS_MS:
        target = ms * fs / 1000.0
        add(f"pshift_ms_{ms}", edits.p_shift(timeline, rmarks, p_off, target, rebuild=True))
        add(f"prwarp_ms_{ms}", edits.segment_duration(timeline, rmarks, "pr", target, rebuild=True))
    for ms in QRS_TARGETS_MS:
        target = ms * fs / 1000.0
        add(f"qrs_ms_{ms}", edits.segment_duration(timeline, rmarks, "qrs", target, rebuild=True))
    own = rmarks[:, 2] - rmarks[:, 1]
    for f in RULER_QRS_FACTORS:
        add(f"qrs_x{f}", edits.segment_duration(timeline, rmarks, "qrs", own * f, rebuild=True))
    for f in AMPLITUDE_FACTORS:
        items[f"qrs_amp{f}"] = to_data(edits.segment_amplitude(timeline, rmarks, "qrs", f).timeline)
    inputs = as_inputs(intact)
    batch = inputs["subgraph_node_batch"]
    pos = [b.node_pos for b in timeline.beats]

    def nodes(lo: np.ndarray, hi: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(
            np.concatenate([(p > a) & (p <= b) for p, a, b in zip(pos, lo, hi, strict=True)])
        )

    masks = {
        "prominence_qrs": nodes(marks[:, 1], marks[:, 2]),
        "ruler_qrs": nodes(rmarks[:, 1], rmarks[:, 2]),
        "terminal": nodes(marks[:, 2], rmarks[:, 2]),
    }
    t_nodes = nodes(marks[:, 3], marks[:, 4])
    meta["terminal_nodes"] = int(masks["terminal"].sum())
    meta["terminal_in_t"] = int((masks["terminal"] & t_nodes).sum())
    meta["qrs_offset_gap_ms"] = (
        float(np.nanmedian(rmarks[:, 2] - marks[:, 2]) * 1000 / fs)
        if np.isfinite(rmarks[:, 2] - marks[:, 2]).any()
        else None
    )
    generator = torch.Generator().manual_seed(exam)
    for name, mask in masks.items():
        if not bool(mask.any()):
            continue
        try:
            items[f"delete:{name}"] = _delete(inputs, mask, intact.y)
        except EmptyExamError:
            continue
        if name == "terminal":
            window = contiguous_outside_nodes(mask, batch, generator)
            items["contiguous:terminal"] = _delete(inputs, window, intact.y)
    return items, meta


def ruler_marks(
    timeline: ExamTimeline, marks: np.ndarray, ruler: dict
) -> tuple[np.ndarray, np.ndarray]:
    """Beat landmarks with the ruler's P onset, QRS onset and QRS offset in columns 0-2
    (Prominence T onset and offset kept), and the ruler's P offset."""
    rel = np.array([ruler[k] for k in ("p_on", "q_on", "q_off", "p_off")], dtype=np.float64)
    at = edits.template_landmarks(timeline, ruler["peaks_s"], rel)
    rmarks = marks.copy()
    rmarks[:, :3] = at[:, :3]
    return rmarks, at[:, 3]


def morphology_items(
    timeline: ExamTimeline, marks: np.ndarray, ruler: dict, positive: list[str], exam: int
) -> tuple[dict, dict]:
    rmarks, _ = ruler_marks(timeline, marks, ruler)
    qrs, t_win = rmarks[:, 1:3], marks[:, 3:5]
    rng = np.random.default_rng(exam)
    items: dict[str, HierData] = {}
    meta: dict[str, Any] = {}
    for cls in positive:
        leads = MORPHOLOGY_LEADS[cls]
        beats, before = edits.beats_with_two_maxima(timeline, qrs, leads)
        for tau in MORPHOLOGY_TAUS:
            notch, main = edits.collapse_extrema(timeline, qrs, leads, tau)
            matched, short = edits.matched_window_nodes(timeline, qrs, notch, main, rng)
            wrong, _ = edits.collapse_extrema(timeline, qrs, GRAFT_LEADS["inferior"], tau)
            t_nodes, _ = edits.collapse_extrema(timeline, t_win, leads, tau)
            masks = {"notch": notch, "matched": matched, "wrong_leads": wrong, "t_window": t_nodes}
            for name, mask in masks.items():
                key = f"{cls}:{name}:{tau}"
                meta[f"{key}:nodes"] = int(mask.sum())
                edited = timeline
                if mask.any():
                    edited = edits.interpolate_nodes(timeline, mask)
                    items[key] = to_data(edited)
                if name == "notch":
                    _, after = edits.beats_with_two_maxima(edited, qrs, leads)
                    meta[f"{key}:beats"] = beats
                    meta[f"{key}:two_maxima_before"] = before
                    meta[f"{key}:two_maxima_after"] = after
            meta[f"{cls}:matched:{tau}:short"] = short
    meta["aligned_beats"] = int(np.isfinite(qrs).all(1).sum())
    meta["quality_qrs"] = ruler["quality"]["quality_qrs"]
    return items, meta


def prrate_items(
    timeline: ExamTimeline, marks: np.ndarray, ruler: dict, hr_bpm: float | None
) -> tuple[dict, dict]:
    fs = timeline.fs
    rmarks, p_off = ruler_marks(timeline, marks, ruler)
    items: dict[str, HierData] = {}
    meta: dict[str, Any] = {
        "p_beats": int(np.isfinite(np.c_[rmarks[:, 0], p_off]).all(1).sum()),
        "quality_pr": ruler["quality"]["quality_pr"],
    }
    starts: dict[str, tuple[ExamTimeline, np.ndarray, np.ndarray]] = {
        "native": (timeline, rmarks, p_off)
    }
    for bpm in PR_RATE_BPM if hr_bpm is not None else ():
        res = edits.interval_preserving_rate(timeline, np.c_[rmarks, p_off], hr_bpm / bpm)
        meta[f"rate_{bpm}"] = res.unchanged_fraction
        if res.unchanged_fraction > MAX_UNCHANGED_FRACTION:
            continue
        assert res.landmarks is not None
        starts[f"rate_{bpm}"] = (res.timeline, res.landmarks[:, :5], res.landmarks[:, 5])
        items[f"rate_{bpm}"] = to_data(res.timeline)
    limb = np.array([b.lead in LIMB_LEADS for b in timeline.beats])
    starts["limb"] = (timeline, np.where(limb[:, None], rmarks, np.nan), p_off)
    pr = rmarks[:, 1] - rmarks[:, 0]
    for ms in PR_TARGETS_MS:
        target = ms * fs / 1000.0
        for name, (tl, lm, off) in starts.items():
            res = edits.p_shift(tl, lm, off, target, rebuild=True)
            items[f"{name}:pshift_ms_{ms}"] = to_data(res.timeline)
            meta[f"{name}:pshift_ms_{ms}"] = res.unchanged_fraction
        res = edits.t_shift(timeline, marks, pr - target, rebuild=True)
        items[f"decoy:tshift_ms_{ms}"] = to_data(res.timeline)
        meta[f"decoy:tshift_ms_{ms}"] = res.unchanged_fraction
    return items, meta


def sinus_items(
    timeline: ExamTimeline,
    marks: np.ndarray,
    ruler: dict,
    hr_bpm: float | None,
    labels: np.ndarray,
    classes: list[str],
) -> tuple[dict, dict]:
    rmarks, p_off = ruler_marks(timeline, marks, ruler)
    windows = {"p_removed": np.c_[rmarks[:, 0], p_off], "t_removed": marks[:, 3:5]}
    items: dict[str, HierData] = {}
    meta: dict[str, Any] = {"quality_pr": ruler["quality"]["quality_pr"]}

    def remove(tl: ExamTimeline, scale: float, prefix: str) -> None:
        for name, bounds in windows.items():
            mask = edits.window_nodes(tl, bounds * scale)
            meta[f"{prefix}{name}:nodes"] = int(mask.sum())
            if mask.any():
                items[f"{prefix}{name}"] = to_data(edits.interpolate_nodes(tl, mask))

    if any(labels[classes.index(c)] for c in SINUS_RATE_BPM):
        remove(timeline, 1.0, "")
    for cls, bpm in SINUS_RATE_BPM.items():
        if labels[classes.index(cls)] or hr_bpm is None:
            continue
        factor = hr_bpm / bpm
        tl = edits.uniform_rate(timeline, factor, rebuild=True)
        items[f"{cls}:rate"] = to_data(tl)
        remove(tl, factor, f"{cls}:rate+")
    return items, meta


class ExamWork(Dataset):
    """Model-independent items of one exam, built in a loader worker."""

    def __init__(
        self,
        dataset_path: Path,
        records: dict[int, list],
        blocks: list[str],
        exams: list[int],
        af_ratios: np.ndarray,
        seed: int,
        pools: dict[str, list[int]],
        classes: list[str],
        ruler: dict[int, dict],
    ) -> None:
        self.dataset_path = dataset_path
        self.records = records
        self.blocks = blocks
        self.exams = exams
        self.af_ratios = af_ratios
        self.seed = seed
        self.pools = pools
        self.classes = classes
        self.ruler = ruler
        self._source: TimelineSource | None = None

    def __len__(self) -> int:
        return len(self.exams)

    def __getitem__(self, i: int) -> dict:
        if self._source is None:
            self._source = TimelineSource(h5py.File(self.dataset_path, "r"))
        e = self.exams[i]
        timeline = self._source.exam(e)
        records = self.records.get(e, [])
        marks = edits.beat_landmarks(records, timeline)
        intact = to_data(timeline)
        rng = np.random.default_rng([self.seed, e])
        desc = {**rhythm_descriptors(timeline), **interval_descriptors(marks, timeline.fs)}
        groups: dict[str, dict[str, HierData]] = {"intact": {"intact": intact}}
        meta: dict[str, Any] = {}

        def put(name: str, result: tuple[dict, dict]) -> None:
            groups[name], meta[name] = result

        if "interventions" in self.blocks:
            g: dict[str, HierData] = {}
            for k in range(N_SHUFFLES):
                g |= three_ways(intact, to_data(edits.shuffled(timeline, rng)), f"shuffled_{k}")
            g |= three_ways(intact, to_data(edits.template(timeline, keep_rr=False)), "template")
            g |= three_ways(intact, to_data(edits.template(timeline, keep_rr=True)), "template_rr")
            g |= three_ways(intact, to_data(edits.rr_regularized(timeline)), "rr_regularized")
            for k in range(N_IRREGULAR_DRAWS):
                tl = edits.rr_irregularized(timeline, self.af_ratios, rng)
                g |= three_ways(intact, to_data(tl), f"rr_irregularized_{k}")
            if desc["hr_bpm"] is not None:
                for t in RATE_TARGETS_BPM:
                    tl = edits.uniform_rate(timeline, desc["hr_bpm"] / t)
                    g |= three_ways(intact, to_data(tl), f"rate_{t}")
                    tl = edits.uniform_rate(timeline, desc["hr_bpm"] / t, rebuild=True)
                    g[f"gap_rule:rate_{t}"] = to_data(tl)
            groups["interventions"] = g
        if "diastolic" in self.blocks and desc["hr_bpm"] is not None:
            g, unchanged = {}, {}
            for t in DIASTOLIC_TARGETS_BPM:
                res = edits.interval_preserving_rate(timeline, marks, desc["hr_bpm"] / t)
                unchanged[f"rate_{t}"] = res.unchanged_fraction
                if res.unchanged_fraction <= MAX_UNCHANGED_FRACTION:
                    g |= three_ways(intact, to_data(res.timeline), f"rate_{t}")
            groups["diastolic"] = g
            meta["diastolic_unchanged_fraction"] = unchanged
        if "regions" in self.blocks and records:
            put("regions", region_items(timeline, records, intact, e))
        if "segments" in self.blocks:
            put("segments", segment_items(timeline, marks))
        if "chords" in self.blocks:
            put("chords", chord_items(timeline, marks, intact, e))
        if "pwave" in self.blocks:
            g, m = {}, {}
            for ms in PR_CROSS_TARGETS_MS:
                target = ms * timeline.fs / 1000.0
                across = edits.pr_across_beats(timeline, marks, target)
                within = edits.segment_duration(timeline, marks, "pr", target, rebuild=True)
                g[f"pr_ms_{ms}:across"] = to_data(across.timeline)
                g[f"pr_ms_{ms}:within"] = to_data(within.timeline)
                m[f"pr_ms_{ms}"] = {
                    "across_unchanged_fraction": across.unchanged_fraction,
                    "crossed_fraction": across.crossed_fraction,
                    "within_unchanged_fraction": within.unchanged_fraction,
                }
            put("pwave", (g, m))
        labels = timeline.labels
        if e in self.ruler:
            ruler = self.ruler[e]
            hr = desc["hr_bpm"]
            if "ruler" in self.blocks:
                put("ruler", ruler_items(timeline, marks, ruler, intact, e))
            if "morphology" in self.blocks:
                positive = [c for c in MORPHOLOGY_LEADS if labels[self.classes.index(c)]]
                if positive:
                    put("morphology", morphology_items(timeline, marks, ruler, positive, e))
            if "prrate" in self.blocks and not labels[self.classes.index("1dAVb")]:
                put("prrate", prrate_items(timeline, marks, ruler, hr))
            if "sinus" in self.blocks:
                put("sinus", sinus_items(timeline, marks, ruler, hr, labels, self.classes))
        if "grafts" in self.blocks:
            source = self._source

            def donor_of(d: int) -> tuple[ExamTimeline, np.ndarray]:
                tl = source.exam(d)
                return tl, edits.beat_landmarks(self.records.get(d, []), tl)

            rank = {k: v.index(e) for k, v in self.pools.items() if e in v}
            put(
                "grafts",
                graft_items(timeline, marks, labels, rank, self.pools, donor_of, self.classes),
            )
        return {
            "exam": e,
            "descriptors": desc,
            "groups": groups,
            "meta": meta,
            "boundary_first": int(sum(b.boundary == BoundaryType.FIRST for b in timeline.beats)),
        }


@torch.no_grad()
def score(
    models: list[LynxECGModel],
    hooks: list[ReadoutDrop],
    items: list[HierData],
    device: torch.device,
    max_nodes: int,
    references: list[LeadTokenReference] | None,
) -> tuple[list[np.ndarray], list[np.ndarray] | None]:
    """``[len(items), C]`` logits per model and, with ``references``, the ``[len(items)]``
    lead-token distance of each item from the validation exams."""
    out: list[list[np.ndarray]] = [[] for _ in models]
    dist: list[list[np.ndarray]] = [[] for _ in models]
    for item in items:
        if not hasattr(item, "readout_drop"):
            item.readout_drop = torch.zeros(item.x.shape[0], dtype=torch.bool)
    chunk: list[HierData] = []
    nodes = 0
    for item in [*items, None]:
        if item is not None and (not chunk or nodes + item.x.shape[0] <= max_nodes):
            chunk.append(item)
            nodes += item.x.shape[0]
            continue
        batch = Batch.from_data_list(chunk).to(device)
        kwargs = batch_to_forward_kwargs(batch)
        for m, (model, hook) in enumerate(zip(models, hooks, strict=True)):
            hook.drop = batch.readout_drop
            if references is None:
                out[m].append(model(**kwargs).logits.float().cpu().numpy())
            else:
                tokens, present, logits = lead_tokens(model, kwargs)
                out[m].append(logits.float().cpu().numpy())
                dist[m].append(references[m].distance(tokens, present).cpu().numpy())
            hook.drop = None
        if item is not None:
            chunk, nodes = [item], item.x.shape[0]
    logits = [np.concatenate(o) for o in out]
    return logits, None if references is None else [np.concatenate(d) for d in dist]


@torch.no_grad()
def lead_and_unit_block(
    model: LynxECGModel,
    intact: HierData,
    device: torch.device,
    blocks: list[str],
    state_reference: LeadTokenReference | None,
) -> dict:
    inputs = batch_to_forward_kwargs(Batch.from_data_list([intact]).to(device))
    pool = model.class_query_pool
    assert pool is not None
    captured: list[torch.Tensor] = []
    hook = pool.mlp.register_forward_hook(lambda _m, _a, out: captured.append(out))
    try:
        out = model(**inputs, return_attention=True)
        tokens, present, _ = lead_tokens(model, inputs)
    finally:
        hook.remove()
    result: dict[str, Any] = {}
    if "units" in blocks:
        result["units"] = captured[0][0].float().cpu().numpy().round(5).tolist()
    if "leads" in blocks:
        game = exact_lead_shapley(model, tokens[0], present[0])
        assert out.attention is not None and out.attention.inter_lead_per_class is not None
        game["attention"] = out.attention.inter_lead_per_class[0].float().cpu().numpy().tolist()
        result["leads"] = game
    if "interactions" in blocks:
        result["interactions"] = lead_interactions(
            model, tokens[0], present[0], TERRITORIES, state_reference
        )
    return result


def region_record(reg: dict[str, np.ndarray], intact: np.ndarray, meta: dict) -> dict:
    """The eight-state game per availability rule, in the layout of the paper's audit."""
    out = {}
    for rule in (AvailabilityRule.BEAT_COMPLETE, AvailabilityRule.PER_REGION):
        states = {
            "intact": intact,
            **{s: reg[f"{rule}:{s}"] for s in EIGHT_STATE_ORDER[1:] if f"{rule}:{s}" in reg},
        }
        shapley: list[dict | None] = [None] * intact.size
        if len(states) == len(EIGHT_STATE_ORDER):
            shapley = [
                dict(
                    exact_regional_shapley(
                        {s: float(states[s][c]) for s in EIGHT_STATE_ORDER}
                    ).contributions
                )
                for c in range(intact.size)
            ]
        out[str(rule)] = {
            "state_logits": {s: v.tolist() for s, v in states.items()},
            "shapley_logit": shapley,
            "region_available_units": meta[f"{rule}:available_units"],
            "beat_complete_units": meta["beat_complete_units"],
            "n_units": meta["n_units"],
            "region_nodes": meta[f"{rule}:region_nodes"],
        }
    return out


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument(
        "--runs",
        nargs="+",
        required=True,
        type=seed_path_type("SEED=CHECKPOINT"),
        metavar="SEED=CHECKPOINT",
    )
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--delineation-qc", type=Path, required=True)
    p.add_argument(
        "--donor-dataset",
        type=Path,
        required=True,
        help="the training HDF5; its AF-positive val exams give the R-R ratios of rr_irregularized",
    )
    p.add_argument("--split-file", type=Path, required=True, help="the split of --donor-dataset")
    p.add_argument("--blocks", nargs="+", choices=BLOCKS, default=list(BLOCKS))
    p.add_argument("--random-weights", action="store_true", help="score freshly initialized copies")
    p.add_argument("--device", default="auto")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--max-nodes", type=int, default=400_000)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--limit", type=int, default=0, help="smoke test: first N exams only")
    p.add_argument(
        "--shard",
        nargs=2,
        type=int,
        default=(0, 1),
        metavar=("K", "N"),
        help="score only the exams with index K mod N; the report names the shard",
    )
    p.add_argument(
        "--ood-dir",
        type=Path,
        help="seed<S>.npz lead-token references from lead_token_reference.py; adds the "
        "distance of every scored item",
    )
    p.add_argument(
        "--ruler-csv",
        type=Path,
        help="for the ruler block: one row per exam_id with p_on, p_off, q_on and q_off (ms from "
        "the median beat's R peak, empty when not measured), peaks_s (the record's R peaks in "
        "seconds, space-separated), and quality_pr and quality_qrs (whether the ruler's PR and "
        "QRS pass its quality rule; copied to the report)",
    )
    return p


def load_models(
    runs: list[SeedPathArgument], dataset_path: Path, device: torch.device, random_weights: bool
):
    models, thresholds, meta = [], [], None
    for run in runs:
        bundle = load_checkpoint_and_dataset(run.path.resolve(), dataset_path, device)
        with bundle:
            model: LynxECGModel = bundle.model
            meta = bundle.meta
            if random_weights:
                model = random_weight_model(model, run.seed)
                thresholds.append(None)
            else:
                thresholds.append(
                    require_checkpoint_thresholds(
                        bundle.state, num_classes=len(meta.class_names)
                    ).tolist()
                )
        model.eval()
        models.append(model)
    assert meta is not None
    return models, thresholds, list(meta.class_names)


def read_ruler(path: Path, exam_ids: list[str]) -> dict[int, dict]:
    """Ruler landmarks of the exams with a measured QRS, keyed by exam index."""
    import pandas as pd

    table = pd.read_csv(path, dtype={"exam_id": str}).set_index("exam_id")
    out = {}
    for e, exam_id in enumerate(exam_ids):
        if exam_id not in table.index:
            continue
        row = table.loc[exam_id]
        if pd.isna(row["q_on"]) or pd.isna(row["peaks_s"]):
            continue
        out[e] = {k: float(row[k]) for k in ("p_on", "p_off", "q_on", "q_off")} | {
            "peaks_s": np.array(str(row["peaks_s"]).split(), dtype=np.float64),
            "quality": {k: bool(row[k]) for k in ("quality_pr", "quality_qrs")},
        }
    return out


def main() -> None:
    args = _parser().parse_args()
    device = resolve_device(args.device)
    dataset_path = args.dataset.resolve()
    models, thresholds, classes = load_models(args.runs, dataset_path, device, args.random_weights)
    references = None
    state_references: list[LeadTokenReference | None] = [None for _ in args.runs]
    if args.ood_dir is not None:
        assert not args.random_weights, "the references belong to the trained weights"
        references = [
            LeadTokenReference.load(args.ood_dir / f"seed{run.seed}.npz", device)
            for run in args.runs
        ]
        if "interactions" in args.blocks:
            state_references = [
                LeadTokenReference.load(args.ood_dir / f"seed{run.seed}_states.npz", device)
                for run in args.runs
            ]
    hooks = [ReadoutDrop() for _ in models]
    for model, hook in zip(models, hooks, strict=True):
        assert model.regional_readout is not None
        model.regional_readout.register_forward_pre_hook(hook)
    report = load_delineation_qc_report(args.delineation_qc.resolve())
    if Path(report.dataset.path).resolve() != dataset_path:
        raise SystemExit("delineation QC was built on a different HDF5")
    records: dict[int, list] = {}
    for record in report.records:
        records.setdefault(record.exam_idx, []).append(record)
    del report

    with h5py.File(dataset_path, "r") as h5:
        source = TimelineSource(h5)
        n_exams = len(source) if args.limit <= 0 else min(args.limit, len(source))
        labels = source.labels
        exam_ids = [decode_vlen_str(v) for v in h5["exam_id"][:]]

    af_ratios = af_donor_ratios(args.donor_dataset.resolve(), args.split_file)
    pools = {
        "normal": [e for e in range(len(labels)) if not labels[e].any() and e in records],
        **{c: np.flatnonzero(labels[:, classes.index(c)]).tolist() for c in classes},
    }
    work = ExamWork(
        dataset_path,
        records,
        args.blocks,
        [e for e in range(n_exams) if e % args.shard[1] == args.shard[0]],
        af_ratios,
        seed=0,
        pools=pools,
        classes=classes,
        ruler=read_ruler(args.ruler_csv, exam_ids) if RULER_BLOCKS & set(args.blocks) else {},
    )
    loader = DataLoader(work, batch_size=None, num_workers=args.workers, collate_fn=lambda x: x)
    exams: list[list[dict]] = [[] for _ in models]
    from tqdm import tqdm

    for job in tqdm(loader, total=len(work), unit="exam", mininterval=30):
        e = job["exam"]
        names, items = [], []
        for group, members in job["groups"].items():
            for name, item in members.items():
                names.append((group, name))
                items.append(item)
        logits, distances = score(models, hooks, items, device, args.max_nodes, references)
        intact = job["groups"]["intact"]["intact"]
        for m, model in enumerate(models):
            rows: dict[str, dict[str, np.ndarray]] = {}
            for (group, name), row in zip(names, logits[m], strict=True):
                rows.setdefault(group, {})[name] = row
            record: dict[str, Any] = {
                "exam_index": e,
                "exam_id": exam_ids[e],
                "labels": labels[e].tolist(),
                **job["descriptors"],
                "intact_logits": rows["intact"]["intact"].tolist(),
            }
            for group in BLOCKS:
                if group in rows and group != "regions":
                    record[group] = {k: v.tolist() for k, v in rows[group].items()}
            record["meta"] = job["meta"]
            if distances is not None:
                record["ood"] = {}
                for (group, name), d in zip(names, distances[m], strict=True):
                    record["ood"].setdefault(group, {})[name] = float(d)
            if "regions" in rows:
                record["regions"] = region_record(
                    rows["regions"], rows["intact"]["intact"], job["meta"]["regions"]
                )
                record["region_controls"] = {
                    k: v.tolist()
                    for k, v in rows["regions"].items()
                    if ":" in k
                    and k.split(":")[0] in ("random", "contiguous", "readout_only", "interpolated")
                }
            if {"leads", "units", "interactions"} & set(args.blocks):
                record |= lead_and_unit_block(
                    model, intact, device, args.blocks, state_references[m]
                )
            exams[m].append(record)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    prefix = "random_seed" if args.random_weights else "seed"
    for run, model, thr, ex in zip(args.runs, models, thresholds, exams, strict=True):
        pool = model.class_query_pool
        assert pool is not None
        out = {
            "seed": run.seed,
            "checkpoint_path": str(run.path.resolve()),
            "random_weights": args.random_weights,
            "dataset_path": str(dataset_path),
            "class_order": classes,
            "decision_thresholds": thr,
            "blocks": list(args.blocks),
            "rate_targets_bpm": list(RATE_TARGETS_BPM),
            "diastolic_targets_bpm": list(DIASTOLIC_TARGETS_BPM),
            "pr_targets_ms": list(PR_TARGETS_MS),
            "qrs_targets_ms": list(QRS_TARGETS_MS),
            "duration_factors": list(DURATION_FACTORS),
            "amplitude_factors": list(AMPLITUDE_FACTORS),
            "n_af_donor_ratios": int(af_ratios.size),
            "class_weight": pool.class_weight.detach().float().cpu().numpy().tolist(),
            "class_bias": pool.class_bias.detach().float().cpu().numpy().tolist(),
            "region_order": list(REGIONS),
            "territories": TERRITORIES,
            "morphology_taus": list(MORPHOLOGY_TAUS),
            "pr_rate_bpm": list(PR_RATE_BPM),
            "sinus_rate_bpm": SINUS_RATE_BPM,
            "exams": ex,
        }
        k, n = args.shard
        suffix = "" if n == 1 else f".shard{k}of{n}"
        (args.output_dir / f"{prefix}{run.seed}{suffix}.json").write_text(json.dumps(out))


if __name__ == "__main__":
    main()
