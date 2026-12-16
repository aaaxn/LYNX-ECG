"""Per-exam pipeline orchestration.

All recoverable failures (R-peak detection failures, degenerate beats,
leads with too few valid beats, exams with no valid leads) are returned
as structured ``SkipEvent`` entries; only logic errors / bugs raise.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import Any

import numpy as np

from config.models import DEFAULT_POST_R_FRACTION, DatasetConfig
from dataset.kernels import (
    BEAT_ANCHOR_OUT_OF_BOUNDS,
    BEAT_DURATION_OUT_OF_RANGE,
    BEAT_FLAT_AMPLITUDE,
    BEAT_KEPT,
    BEAT_NAN_OR_INF,
    BEAT_PIP_INVALID_OUTPUT,
    BEAT_TOO_FEW_SAMPLES,
    FEATURE_AMPLITUDE,
    FEATURE_DT_CONSECUTIVE,
    FEATURE_T_NORM_BEAT,
    beat_graphs,
    beat_spans,
)
from dataset.labels import validate_label_definition, validate_label_vector
from dataset.loaders import ExamSample, prepare_exam_sample
from dataset.normalization import DegenerateAmplitudeError, p95_lead_median_scale
from dataset.nvg_int import nvg_time_int_count_batch
from dataset.qc import SkipEvent
from dataset.records import (
    CompactExamBatch,
    ExamMetadata,
    ExamResult,
    LeadResult,
    LeadSummary,
    PackedGraphBatch,
    concat_packed,
)
from dataset.reduction import BeatReducer, LeadPrep, LeadRejected, build_reducer
from dataset.rpeaks import RPeakFailure, RPeakResult, detect_rpeaks
from dataset.schema import EDGE_INDEX_DTYPE, MAX_NODES_PER_GRAPH
from dataset.vcg_rpeaks import (
    BEAT_SPAN_OVERFLOW,
    GlobalRPeakFailure,
    GlobalRPeakResult,
    detect_global_vcg_peaks,
    dominant_lead_polarity,
    global_beat_spans,
)
from dataset.vw_pip import lead_vw_pip_select

_FEATURE_CODES = {
    "amplitude": FEATURE_AMPLITUDE,
    "t_norm_beat": FEATURE_T_NORM_BEAT,
    "dt_consecutive": FEATURE_DT_CONSECUTIVE,
}
_BEAT_QC_REASONS = {
    BEAT_TOO_FEW_SAMPLES: "beat_too_few_samples",
    BEAT_NAN_OR_INF: "beat_nan_or_inf",
    BEAT_DURATION_OUT_OF_RANGE: "beat_duration_out_of_range",
    BEAT_FLAT_AMPLITUDE: "beat_flat_amplitude",
    BEAT_ANCHOR_OUT_OF_BOUNDS: "beat_anchor_out_of_bounds",
    BEAT_SPAN_OVERFLOW: "beat_span_overflow",
}


def _feature_codes(feature_names: Sequence[str]) -> np.ndarray:
    unknown = [name for name in feature_names if name not in _FEATURE_CODES]
    if unknown:
        raise ValueError(f"Unknown node feature: {unknown[0]!r}")
    return np.array([_FEATURE_CODES[name] for name in feature_names], dtype=np.int64)


def _skip_lead(
    exam_id: str, lead: int, skips: list[SkipEvent], reason: str, details: dict[str, Any]
) -> LeadResult:
    skips.append(
        SkipEvent(level="lead", reason=reason, exam_id=exam_id, lead=lead, details=details)
    )
    return LeadResult(lead=lead, valid=False, skips=skips)


def _process_lead(
    *,
    exam_sample: ExamSample,
    lead_idx: int,
    config: DatasetConfig,
    reducer: BeatReducer,
    prep: LeadPrep | LeadRejected | None,
) -> LeadResult:
    exam_id = exam_sample.exam_id
    sampling_rate = int(exam_sample.sampling_rate)
    skips: list[SkipEvent] = []

    if lead_idx >= exam_sample.signal.shape[0] or lead_idx < 0:
        return _skip_lead(
            exam_id,
            lead_idx,
            skips,
            "lead_index_out_of_bounds",
            {"signal_leads": int(exam_sample.signal.shape[0])},
        )

    assert prep is not None
    lead_signal = np.ascontiguousarray(exam_sample.signal[lead_idx], dtype=np.float32)

    if isinstance(prep, LeadRejected):
        return _skip_lead(exam_id, lead_idx, skips, prep.reason, dict(prep.details))

    rpeak_res = detect_rpeaks(
        lead_signal,
        sampling_rate=sampling_rate,
        polarity_mode=config.rpeak_detection.polarity_mode,
        min_count=int(config.qc.rpeak_min_count),
        hr_range_bpm=tuple(config.qc.rpeak_hr_range_bpm),
    )

    if isinstance(rpeak_res, RPeakFailure):
        return _skip_lead(exam_id, lead_idx, skips, rpeak_res.reason, dict(rpeak_res.details))

    assert isinstance(rpeak_res, RPeakResult)

    qc = config.qc
    peaks = np.ascontiguousarray(rpeak_res.peaks, dtype=np.int64)
    starts, ends, boundary, status = beat_spans(
        lead_signal,
        peaks,
        sampling_rate,
        float(qc.beat_rr_range_seconds[0]),
        float(qc.beat_rr_range_seconds[1]),
        float(qc.beat_min_amplitude),
        int(qc.min_samples_per_beat),
        bool(qc.skip_duration_check_for_boundary_beats),
    )
    selected, selected_ptr, failed = reducer.select_lead(
        lead_signal, prep, starts, ends, peaks, status
    )
    for b in failed:
        status[b] = BEAT_PIP_INVALID_OUTPUT
    expected_count, anchors = reducer.lead_contract(starts, ends, peaks)
    node_counts, edge_counts, node_x, node_t, node_original, edges = beat_graphs(
        lead_signal,
        np.ascontiguousarray(reducer.amplitude_source(lead_signal, prep), dtype=np.float32),
        starts,
        ends,
        status,
        selected,
        selected_ptr,
        expected_count,
        anchors,
        sampling_rate,
        _feature_codes(config.node_features),
    )

    for b in np.flatnonzero(status != BEAT_KEPT).tolist():
        code = int(status[b])
        start, end = int(starts[b]), int(ends[b])
        if code in _BEAT_QC_REASONS:
            reason = _BEAT_QC_REASONS[code]
            details: dict[str, Any] = {
                "boundary_type": int(boundary[b]),
                "duration_sec": float((end - start + 1) / float(sampling_rate)),
                "start_sample": start,
                "end_sample": end,
                "r_peak_sample": int(peaks[b]),
            }
        elif failed.get(b) is not None:
            reason = "pip_invalid_output"
            details = {"exception": failed[b]}
        else:
            reason = "pip_invalid_output"
            details = {
                "method": config.node_reduction.method,
                "n_beat_samples": end - start + 1,
                "selected_size": int(selected_ptr[b + 1] - selected_ptr[b]),
            }
        skips.append(
            SkipEvent(
                level="beat",
                reason=reason,
                exam_id=exam_id,
                lead=lead_idx,
                beat_index=b,
                details=details,
            )
        )

    kept = np.flatnonzero(status == BEAT_KEPT)
    if kept.size >= int(config.qc.min_valid_beats_per_lead):
        kept_nodes = node_counts[kept]
        if kept_nodes.size and int(kept_nodes.max()) > MAX_NODES_PER_GRAPH:
            beat = int(kept[np.argmax(kept_nodes)])
            raise ValueError(
                f"Graph (exam_id={exam_id!r}, lead={lead_idx}, beat={beat}) has "
                f"{int(kept_nodes.max())} nodes; edge_index storage uses int16, "
                f"which supports at most {MAX_NODES_PER_GRAPH} nodes per graph."
            )
        packed = PackedGraphBatch(
            n_graphs=int(kept.size),
            node_x=node_x,
            node_t=node_t,
            node_original_sample=node_original,
            edge_index=edges.astype(EDGE_INDEX_DTYPE),
            node_counts=kept_nodes,
            edge_counts=edge_counts[kept],
            scalars={
                "graph_lead": np.full(kept.size, lead_idx, dtype=np.int16),
                "graph_beat_index": kept.astype(np.int64),
                "graph_start_sample": starts[kept],
                "graph_end_sample": ends[kept],
                "graph_r_peak_sample": peaks[kept],
                "graph_boundary_type": boundary[kept],
                "graph_rpeak_polarity": np.full(kept.size, rpeak_res.polarity, dtype=np.int8),
                "graph_original_num_nodes": ends[kept] - starts[kept] + 1,
                "graph_reduced_num_nodes": kept_nodes,
            },
        )
        return LeadResult(
            lead=lead_idx,
            valid=True,
            packed=packed,
            skips=skips,
            rpeak_info={
                "polarity": int(rpeak_res.polarity),
                "method": config.rpeak_detection.method,
                "num_peaks": int(rpeak_res.peaks.size),
                **{k: v for k, v in rpeak_res.info.items() if k != "polarity"},
            },
        )

    return _skip_lead(
        exam_id,
        lead_idx,
        skips,
        "too_few_valid_beats",
        {
            "valid_beats": int(kept.size),
            "min_valid_beats_per_lead": int(config.qc.min_valid_beats_per_lead),
            "candidate_beats": int(peaks.size),
        },
    )


def _skip_exam(
    exam_id: str,
    reason: str,
    details: dict[str, Any],
    *,
    leads: list[LeadSummary] | None = None,
    error: str | None = None,
) -> ExamResult:
    return ExamResult(
        exam_id=exam_id,
        success=False,
        leads=leads if leads is not None else [],
        skips=[SkipEvent(level="exam", reason=reason, exam_id=exam_id, details=details)],
        error=error,
    )


def _prepare_compact_signal(
    exam_sample: ExamSample,
    config: DatasetConfig,
) -> tuple[np.ndarray, np.ndarray, int, float]:
    """Filter, resample, and normalize only finite leads so one NaN lead cannot discard an exam.

    Returns ``(signal [n_leads, T_out] float32, lead_finite [n_leads] bool, fs, exam_scale)``.
    Non-finite leads stay zeroed and flagged ``False`` in ``lead_finite``.
    """
    raw = exam_sample.signal
    if raw.ndim != 2:
        raise ValueError(f"signal must be [n_leads, n_samples], got shape {raw.shape}")
    n_leads, n_samples = raw.shape
    lead_finite = np.all(np.isfinite(raw), axis=1)
    finite_idx = np.flatnonzero(lead_finite)
    fs = int(exam_sample.sampling_rate)

    if finite_idx.size == 0:
        out_samples = (
            round(n_samples * int(config.resample_to_hz) / fs)
            if config.resample_to_hz is not None and int(config.resample_to_hz) != fs
            else n_samples
        )
        out_fs = int(config.resample_to_hz) if config.resample_to_hz is not None else fs
        return np.zeros((n_leads, max(out_samples, 1)), dtype=np.float32), lead_finite, out_fs, 1.0

    valid_block = np.ascontiguousarray(raw[finite_idx], dtype=np.float32)
    if config.signal_filter is not None:
        from dataset.filtering import apply_bandpass, cached_bandpass_sos

        sos = cached_bandpass_sos(
            sampling_rate=fs,
            highpass_hz=float(config.signal_filter.highpass_hz),
            lowpass_hz=float(config.signal_filter.lowpass_hz),
            order=int(config.signal_filter.order),
        )
        valid_block = apply_bandpass(valid_block, sos=sos)

    if config.resample_to_hz is not None and int(config.resample_to_hz) != fs:
        from dataset.resampling import resample_signal

        valid_block = resample_signal(valid_block, fs, int(config.resample_to_hz))
        fs = int(config.resample_to_hz)

    out_samples = int(valid_block.shape[1])
    signal = np.zeros((n_leads, out_samples), dtype=np.float32)
    signal[finite_idx] = valid_block.astype(np.float32, copy=False)
    lead_finite = lead_finite & np.all(np.isfinite(signal), axis=1)
    signal[~lead_finite] = 0.0

    finite_cfg_leads = [
        int(lead) for lead in config.graph_leads if 0 <= int(lead) < n_leads and lead_finite[lead]
    ]
    if config.amplitude_normalization is not None and finite_cfg_leads:
        if config.amplitude_normalization.method != "p95_lead_median":
            raise ValueError(
                f"unknown amplitude normalization method: {config.amplitude_normalization.method!r}"
            )
        scale = p95_lead_median_scale(signal, finite_cfg_leads)
        if scale is None:
            exam_scale = 1.0
        else:
            exam_scale = float(scale)
            signal[lead_finite] = (signal[lead_finite] / scale).astype(np.float32, copy=False)
    else:
        exam_scale = 1.0

    return signal, lead_finite, fs, exam_scale


def _stabilize_gapless_beats(
    peaks: np.ndarray,
    *,
    n_samples: int,
    fs: int,
    post_r_fraction: float,
    min_rr: float,
    max_rr: float,
    min_samples: int,
    skip_boundary_dur: bool,
    min_valid_beats: int,
    exam_id: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[SkipEvent]]:
    """Iteratively prune failing R-peaks and repartition so surviving beats stay gapless.

    Returns ``(kept_starts, kept_ends, kept_peaks, beat_skips)``. Every surviving beat
    passes QC and forms a strict gapless partition of ``[0, n_samples - 1]`` with
    ``kept_starts[0] == 0``, ``kept_ends[-1] == n_samples - 1``, and
    ``kept_ends[b] + 1 == kept_starts[b + 1]``. If fewer than ``min_valid_beats``
    survive, returns empty arrays alongside the recorded beat skips.
    """
    cur_peaks = np.ascontiguousarray(peaks, dtype=np.int64)
    orig_indices = np.arange(cur_peaks.size, dtype=np.int64)
    beat_skips: list[SkipEvent] = []

    while cur_peaks.size >= min_valid_beats:
        starts, ends, boundary, status = global_beat_spans(
            cur_peaks,
            n_samples,
            fs,
            post_r_fraction,
            min_rr,
            max_rr,
            min_samples,
            skip_boundary_dur,
        )
        bad = np.flatnonzero(status != BEAT_KEPT)
        if bad.size == 0:
            return starts, ends, cur_peaks, beat_skips

        worst_idx = int(bad[0])
        worst_key = (0, 0)
        for cand_i, b in enumerate(bad.tolist()):
            code = int(status[b])
            span = int(ends[b] - starts[b] + 1)
            prio = 0 if code in (BEAT_SPAN_OVERFLOW, BEAT_ANCHOR_OUT_OF_BOUNDS) else 1
            key = (prio, span)
            if cand_i == 0 or key < worst_key:
                worst_key = key
                worst_idx = b

        code = int(status[worst_idx])
        start, end = int(starts[worst_idx]), int(ends[worst_idx])
        beat_skips.append(
            SkipEvent(
                level="beat",
                reason=_BEAT_QC_REASONS.get(code, "beat_rejected"),
                exam_id=exam_id,
                lead=-1,
                beat_index=int(orig_indices[worst_idx]),
                details={
                    "boundary_type": int(boundary[worst_idx]),
                    "duration_sec": float((end - start + 1) / float(fs)),
                    "start_sample": start,
                    "end_sample": end,
                    "r_peak_sample": int(cur_peaks[worst_idx]),
                },
            )
        )
        cur_peaks = np.delete(cur_peaks, worst_idx)
        orig_indices = np.delete(orig_indices, worst_idx)

    empty = np.empty(0, dtype=np.int64)
    return empty, empty, empty, beat_skips


def _process_exam_compact_v2(
    exam_sample: ExamSample,
    config: DatasetConfig,
    source_sampling_rate: int,
) -> ExamResult:
    """Process one exam through the global 3D-VCG + compact_nodes_v2 pipeline."""
    exam_id = exam_sample.exam_id
    signal, lead_finite, fs, exam_scale = _prepare_compact_signal(exam_sample, config)
    n_leads, n_samples = signal.shape
    qc = config.qc

    finite_cfg_count = sum(
        1 for lead in config.graph_leads if 0 <= int(lead) < n_leads and bool(lead_finite[lead])
    )
    if finite_cfg_count < int(qc.min_valid_leads_per_exam):
        lead_summaries = [
            LeadSummary(
                lead=int(lead),
                valid=False,
                n_graphs=0,
                skips=[
                    SkipEvent(
                        level="lead",
                        reason=(
                            "lead_index_out_of_bounds"
                            if (int(lead) < 0 or int(lead) >= n_leads)
                            else "lead_non_finite"
                        ),
                        exam_id=exam_id,
                        lead=int(lead),
                        details={},
                    )
                ],
            )
            for lead in config.graph_leads
            if int(lead) < 0 or int(lead) >= n_leads or not bool(lead_finite[lead])
        ]
        return _skip_exam(
            exam_id,
            "exam_no_valid_leads",
            {
                "valid_leads": finite_cfg_count,
                "min_valid_leads_per_exam": int(qc.min_valid_leads_per_exam),
            },
            leads=lead_summaries,
        )

    rpeak_res = detect_global_vcg_peaks(
        signal,
        config.graph_leads,
        sampling_rate=fs,
        min_count=int(qc.rpeak_min_count),
        hr_range_bpm=tuple(qc.rpeak_hr_range_bpm),
        valid_lead_mask=lead_finite,
    )
    if isinstance(rpeak_res, GlobalRPeakFailure):
        return _skip_exam(exam_id, rpeak_res.reason, dict(rpeak_res.details))
    assert isinstance(rpeak_res, GlobalRPeakResult)

    post_r_fraction = float(config.rpeak_detection.post_r_fraction or DEFAULT_POST_R_FRACTION)
    kept_starts, kept_ends, kept_peaks, exam_skips = _stabilize_gapless_beats(
        rpeak_res.peaks,
        n_samples=n_samples,
        fs=fs,
        post_r_fraction=post_r_fraction,
        min_rr=float(qc.beat_rr_range_seconds[0]),
        max_rr=float(qc.beat_rr_range_seconds[1]),
        min_samples=int(qc.min_samples_per_beat),
        skip_boundary_dur=bool(qc.skip_duration_check_for_boundary_beats),
        min_valid_beats=int(qc.min_valid_beats_per_lead),
        exam_id=exam_id,
    )
    if kept_peaks.size < int(qc.min_valid_beats_per_lead):
        return ExamResult(
            exam_id=exam_id,
            success=False,
            skips=[
                *exam_skips,
                SkipEvent(
                    level="exam",
                    reason="too_few_valid_beats",
                    exam_id=exam_id,
                    details={
                        "valid_beats": int(kept_peaks.size),
                        "min_valid_beats_per_lead": int(qc.min_valid_beats_per_lead),
                        "candidate_beats": int(rpeak_res.peaks.size),
                    },
                ),
            ],
        )

    if int(kept_ends.max()) > 0xFFFFFFFF:
        raise ValueError(
            f"Exam {exam_id!r} end sample {int(kept_ends.max())} exceeds uint32 beat storage limit"
        )

    vw_cfg = config.node_reduction.vw_pip
    assert vw_cfg is not None
    quant_scale = int(config.graph.amplitude_quant_scale or 0)
    assert quant_scale > 0
    max_gap = (
        max(1, round(vw_cfg.max_gap_ms * fs / 1000.0)) if vw_cfg.max_gap_ms is not None else -1
    )
    l2_mode = vw_cfg.metric == "l2"

    num_cfg_leads = len(config.graph_leads)
    lead_mask = 0
    lead_polarity = np.zeros(num_cfg_leads, dtype=np.int8)
    lead_summaries = []
    counts_parts: list[np.ndarray] = []
    t_parts: list[np.ndarray] = []
    y_parts: list[np.ndarray] = []
    valid_leads = 0
    min_amp = float(qc.beat_min_amplitude)

    for pos, lead_idx in enumerate(config.graph_leads):
        lead_i = int(lead_idx)
        if lead_i < 0 or lead_i >= n_leads:
            lead_summaries.append(
                LeadSummary(
                    lead=lead_i,
                    valid=False,
                    n_graphs=0,
                    skips=[
                        SkipEvent(
                            level="lead",
                            reason="lead_index_out_of_bounds",
                            exam_id=exam_id,
                            lead=lead_i,
                            details={"signal_leads": int(n_leads)},
                        )
                    ],
                )
            )
            continue

        if not bool(lead_finite[lead_i]):
            lead_summaries.append(
                LeadSummary(
                    lead=lead_i,
                    valid=False,
                    n_graphs=0,
                    skips=[
                        SkipEvent(
                            level="lead",
                            reason="lead_non_finite",
                            exam_id=exam_id,
                            lead=lead_i,
                            details={},
                        )
                    ],
                )
            )
            continue

        lead_sig = np.ascontiguousarray(signal[lead_i], dtype=np.float32)

        non_flat_beats = 0
        for s_i, e_i in zip(kept_starts.tolist(), kept_ends.tolist(), strict=True):
            seg = lead_sig[s_i : e_i + 1]
            if float(seg.max() - seg.min()) > min_amp:
                non_flat_beats += 1
        if non_flat_beats < int(qc.min_valid_beats_per_lead):
            lead_summaries.append(
                LeadSummary(
                    lead=lead_i,
                    valid=False,
                    n_graphs=0,
                    skips=[
                        SkipEvent(
                            level="lead",
                            reason="lead_flat_amplitude",
                            exam_id=exam_id,
                            lead=lead_i,
                            details={
                                "non_flat_beats": int(non_flat_beats),
                                "min_valid_beats_per_lead": int(qc.min_valid_beats_per_lead),
                            },
                        )
                    ],
                )
            )
            continue

        pol = dominant_lead_polarity(lead_sig, kept_peaks, fs)
        counts_u16, t_u16, y_i16 = lead_vw_pip_select(
            lead_sig,
            kept_starts,
            kept_ends,
            kept_peaks,
            fs,
            int(vw_cfg.target_nodes),
            int(vw_cfg.pip_steps),
            l2_mode,
            bool(vw_cfg.protect_p_t),
            max_gap,
            quant_scale,
        )
        lead_mask |= 1 << pos
        lead_polarity[pos] = np.int8(pol)
        valid_leads += 1
        counts_parts.append(counts_u16)
        t_parts.append(t_u16)
        y_parts.append(y_i16)
        lead_summaries.append(
            LeadSummary(
                lead=lead_i,
                valid=True,
                n_graphs=int(kept_peaks.size),
                rpeak_info={
                    "polarity": int(pol),
                    "method": config.rpeak_detection.method,
                    "num_peaks": int(kept_peaks.size),
                    "median_hr_bpm": float(rpeak_res.median_hr_bpm),
                    "used_kors_vcg": bool(rpeak_res.used_kors_vcg),
                },
            )
        )

    if valid_leads < int(qc.min_valid_leads_per_exam):
        return ExamResult(
            exam_id=exam_id,
            success=False,
            leads=lead_summaries,
            skips=[
                *exam_skips,
                SkipEvent(
                    level="exam",
                    reason="exam_no_valid_leads",
                    exam_id=exam_id,
                    details={
                        "valid_leads": valid_leads,
                        "min_valid_leads_per_exam": int(qc.min_valid_leads_per_exam),
                    },
                ),
            ],
        )

    graph_n_nodes = np.concatenate(counts_parts)
    node_t_sample = np.concatenate(t_parts)
    node_y_q = np.concatenate(y_parts)
    node_ptr = np.empty(graph_n_nodes.size + 1, dtype=np.int64)
    node_ptr[0] = 0
    np.cumsum(graph_n_nodes, dtype=np.int64, out=node_ptr[1:])
    edge_counts = nvg_time_int_count_batch(node_t_sample, node_y_q, node_ptr)
    total_edges = int(np.sum(edge_counts, dtype=np.int64))
    if total_edges > 0xFFFFFFFF:
        raise ValueError(f"Exam {exam_id!r} edge count {total_edges} exceeds uint32")

    metadata = ExamMetadata(
        exam_id=exam_sample.exam_id,
        patient_id=exam_sample.patient_id,
        strat_fold=int(exam_sample.strat_fold),
        labels=exam_sample.labels,
        label_names=exam_sample.label_names,
        label_taxonomy=exam_sample.label_taxonomy,
        source_sampling_rate=source_sampling_rate,
    )
    compact = CompactExamBatch(
        n_exams=1,
        exam_scale=np.array([exam_scale], dtype=np.float32),
        exam_lead_mask=np.array([lead_mask], dtype=np.uint16),
        exam_lead_polarity=lead_polarity.reshape(1, num_cfg_leads),
        exam_n_edges=np.array([total_edges], dtype=np.uint32),
        beats_per_exam=np.array([kept_peaks.size], dtype=np.int64),
        graphs_per_exam=np.array([graph_n_nodes.size], dtype=np.int64),
        nodes_per_exam=np.array([node_t_sample.size], dtype=np.int64),
        beat_start=kept_starts.astype(np.uint32),
        beat_end=kept_ends.astype(np.uint32),
        beat_rpeak=kept_peaks.astype(np.uint32),
        graph_n_nodes=graph_n_nodes,
        node_t_sample=node_t_sample,
        node_y_q=node_y_q,
    )
    return ExamResult(
        exam_id=exam_id,
        success=True,
        metadata=metadata,
        leads=lead_summaries,
        compact=compact,
        skips=exam_skips,
    )


def process_exam(exam_sample: ExamSample, config: DatasetConfig) -> ExamResult:
    """Process one exam through the full pipeline (v1 per-lead or compact_nodes_v2).

    Expects a **raw native-rate** sample: the config-driven source transforms
    (band-pass, resample, amplitude normalization) run here, as the first step.
    Label metadata and values are validated before graph work; a
    ``LabelContractError`` propagates instead of becoming an exam skip. A
    degenerate per-exam amplitude scale is captured as a counted
    ``amplitude_norm_zero_scale`` skip; any other transform failure is captured
    as an ``exam_unexpected_error`` skip like any other per-exam failure.
    """
    label_names, label_taxonomy = validate_label_definition(
        exam_sample.label_names,
        exam_sample.label_taxonomy,
        context=f"exam {exam_sample.exam_id}",
    )
    labels = validate_label_vector(
        exam_sample.labels,
        num_classes=len(label_names),
        context=f"exam {exam_sample.exam_id} labels",
    )
    exam_sample = replace(
        exam_sample,
        labels=labels,
        label_names=label_names,
        label_taxonomy=label_taxonomy,
    )

    source_sampling_rate = int(exam_sample.sampling_rate)
    try:
        if config.is_compact_v2:
            return _process_exam_compact_v2(exam_sample, config, source_sampling_rate)
        exam_sample = prepare_exam_sample(
            exam_sample,
            signal_filter=config.signal_filter,
            resample_to_hz=config.resample_to_hz,
            amplitude_normalization=config.amplitude_normalization,
            graph_leads=config.graph_leads,
        )
        reducer = build_reducer(config.node_reduction)
        n_leads = exam_sample.signal.shape[0]
        in_bounds = [int(lead) for lead in config.graph_leads if 0 <= int(lead) < n_leads]
        signals = np.ascontiguousarray(exam_sample.signal[in_bounds], dtype=np.float32)
        preps = dict(
            zip(
                in_bounds,
                reducer.prepare_leads(signals, int(exam_sample.sampling_rate)),
                strict=True,
            )
        )
        leads_results = [
            _process_lead(
                exam_sample=exam_sample,
                lead_idx=int(lead_idx),
                config=config,
                reducer=reducer,
                prep=preps.get(int(lead_idx)),
            )
            for lead_idx in config.graph_leads
        ]

        lead_summaries = [
            LeadSummary(
                lead=ld.lead,
                valid=ld.valid,
                n_graphs=0 if ld.packed is None else ld.packed.n_graphs,
                skips=ld.skips,
                rpeak_info=ld.rpeak_info,
            )
            for ld in leads_results
        ]

        valid_leads = sum(1 for ld in leads_results if ld.valid)
        if valid_leads < int(config.qc.min_valid_leads_per_exam):
            return _skip_exam(
                exam_sample.exam_id,
                "exam_no_valid_leads",
                {
                    "valid_leads": valid_leads,
                    "min_valid_leads_per_exam": int(config.qc.min_valid_leads_per_exam),
                },
                leads=lead_summaries,
            )

        metadata = ExamMetadata(
            exam_id=exam_sample.exam_id,
            patient_id=exam_sample.patient_id,
            strat_fold=int(exam_sample.strat_fold),
            labels=exam_sample.labels,
            label_names=exam_sample.label_names,
            label_taxonomy=exam_sample.label_taxonomy,
            source_sampling_rate=source_sampling_rate,
        )
        packs = [ld.packed for ld in leads_results if ld.valid and ld.packed is not None]
        return ExamResult(
            exam_id=exam_sample.exam_id,
            success=True,
            metadata=metadata,
            leads=lead_summaries,
            packed=concat_packed(packs) if packs else None,
        )
    except DegenerateAmplitudeError as exc:
        return _skip_exam(exam_sample.exam_id, "amplitude_norm_zero_scale", {"message": str(exc)})
    except Exception as exc:
        error = repr(exc)
        return _skip_exam(
            exam_sample.exam_id, "exam_unexpected_error", {"exception": error}, error=error
        )
