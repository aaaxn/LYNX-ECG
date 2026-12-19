"""Per-exam LYNX v3 (global 3D-VCG + VW-PIP + compact_nodes_v2) builder."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np

from config.models import DatasetConfig
from dataset.filtering import apply_bandpass, cached_bandpass_sos, sosfiltfilt_padlen
from dataset.kernels import (
    BEAT_ANCHOR_OUT_OF_BOUNDS,
    BEAT_DURATION_OUT_OF_RANGE,
    BEAT_FLAT_AMPLITUDE,
    BEAT_KEPT,
    BEAT_NAN_OR_INF,
    BEAT_PIP_INVALID_OUTPUT,
    BEAT_TOO_FEW_SAMPLES,
)
from dataset.labels import validate_label_definition, validate_label_vector
from dataset.loaders import ExamSample
from dataset.normalization import DegenerateAmplitudeError, p95_lead_median_scale
from dataset.nvg_int import nvg_time_int_count_batch
from dataset.qc import SkipEvent
from dataset.records import CompactExamBatch, ExamMetadata, ExamResult, LeadSummary
from dataset.resampling import resample_signal
from dataset.vcg_rpeaks import (
    BEAT_SPAN_OVERFLOW,
    GlobalRPeakFailure,
    GlobalRPeakResult,
    detect_global_vcg_peaks,
    global_beat_spans,
    lead_non_flat_and_polarity,
)
from dataset.vw_pip import lead_vw_pip_select

_BEAT_QC_REASONS = {
    BEAT_TOO_FEW_SAMPLES: "beat_too_few_samples",
    BEAT_NAN_OR_INF: "beat_nan_or_inf",
    BEAT_DURATION_OUT_OF_RANGE: "beat_duration_out_of_range",
    BEAT_FLAT_AMPLITUDE: "beat_flat_amplitude",
    BEAT_ANCHOR_OUT_OF_BOUNDS: "beat_anchor_out_of_bounds",
    BEAT_PIP_INVALID_OUTPUT: "beat_pip_invalid_output",
    BEAT_SPAN_OVERFLOW: "beat_span_overflow",
}


class _SignalTooShortError(ValueError):
    pass


def _skip_lead(
    lead: int, reason: str, exam_id: str, details: dict[str, Any] | None = None
) -> LeadSummary:
    return LeadSummary(
        lead=lead,
        valid=False,
        n_graphs=0,
        skips=[
            SkipEvent(
                level="lead", reason=reason, exam_id=exam_id, lead=lead, details=details or {}
            )
        ],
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
        sos = cached_bandpass_sos(
            sampling_rate=fs,
            highpass_hz=float(config.signal_filter.highpass_hz),
            lowpass_hz=float(config.signal_filter.lowpass_hz),
            order=int(config.signal_filter.order),
        )
        padlen = sosfiltfilt_padlen(sos)
        if valid_block.shape[1] <= padlen:
            raise _SignalTooShortError(
                f"signal length {valid_block.shape[1]} <= filter padlen {padlen}"
            )
        valid_block = apply_bandpass(valid_block, sos=sos)

    if config.resample_to_hz is not None and int(config.resample_to_hz) != fs:
        valid_block = resample_signal(valid_block, fs, int(config.resample_to_hz))
        fs = int(config.resample_to_hz)

    signal = np.zeros((n_leads, int(valid_block.shape[1])), dtype=np.float32)
    signal[finite_idx] = valid_block.astype(np.float32, copy=False)
    lead_finite = lead_finite & np.all(np.isfinite(signal), axis=1)
    signal[~lead_finite] = 0.0

    finite_cfg_leads = [
        int(lead) for lead in config.graph_leads if 0 <= int(lead) < n_leads and lead_finite[lead]
    ]
    if config.amplitude_normalization is not None and finite_cfg_leads:
        scale = p95_lead_median_scale(signal, finite_cfg_leads)
        if scale is None:
            exam_scale = 1.0
        else:
            exam_scale = float(scale)
            signal[lead_finite] = (signal[lead_finite] / scale).astype(np.float32, copy=False)
            lead_finite = lead_finite & np.all(np.isfinite(signal), axis=1)
            signal[~lead_finite] = 0.0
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


def _build_compact_exam(
    exam_sample: ExamSample,
    config: DatasetConfig,
    source_sampling_rate: int,
) -> ExamResult:
    exam_id = exam_sample.exam_id
    signal, lead_finite, fs, exam_scale = _prepare_compact_signal(exam_sample, config)
    n_leads, n_samples = signal.shape
    qc = config.qc

    finite_cfg_count = sum(
        1 for lead in config.graph_leads if 0 <= int(lead) < n_leads and bool(lead_finite[lead])
    )
    if finite_cfg_count < int(qc.min_valid_leads_per_exam):
        lead_summaries = [
            _skip_lead(
                int(lead),
                "lead_index_out_of_bounds"
                if (int(lead) < 0 or int(lead) >= n_leads)
                else "lead_non_finite",
                exam_id,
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

    kept_starts, kept_ends, kept_peaks, exam_skips = _stabilize_gapless_beats(
        rpeak_res.peaks,
        n_samples=n_samples,
        fs=fs,
        post_r_fraction=float(config.rpeak_detection.post_r_fraction),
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
    quant_scale = int(config.graph.amplitude_quant_scale)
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
                _skip_lead(
                    lead_i, "lead_index_out_of_bounds", exam_id, {"signal_leads": int(n_leads)}
                )
            )
            continue
        if not bool(lead_finite[lead_i]):
            lead_summaries.append(_skip_lead(lead_i, "lead_non_finite", exam_id))
            continue

        lead_sig = np.ascontiguousarray(signal[lead_i], dtype=np.float32)
        non_flat_beats, pol = lead_non_flat_and_polarity(
            lead_sig,
            kept_starts,
            kept_ends,
            kept_peaks,
            fs,
            int(qc.min_valid_beats_per_lead),
            min_amp,
        )
        if non_flat_beats < int(qc.min_valid_beats_per_lead):
            lead_summaries.append(
                _skip_lead(
                    lead_i,
                    "lead_flat_amplitude",
                    exam_id,
                    {
                        "non_flat_beats": int(non_flat_beats),
                        "min_valid_beats_per_lead": int(qc.min_valid_beats_per_lead),
                    },
                )
            )
            continue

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
    total_edges = int(
        np.sum(nvg_time_int_count_batch(node_t_sample, node_y_q, node_ptr), dtype=np.int64)
    )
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
    """Process one raw native-rate exam into compact_nodes_v2 format."""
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
        return _build_compact_exam(exam_sample, config, source_sampling_rate)
    except DegenerateAmplitudeError as exc:
        return _skip_exam(exam_sample.exam_id, "amplitude_norm_zero_scale", {"message": str(exc)})
    except _SignalTooShortError as exc:
        return _skip_exam(exam_sample.exam_id, "signal_too_short_for_filter", {"message": str(exc)})
    except Exception as exc:
        error = repr(exc)
        return _skip_exam(
            exam_sample.exam_id, "exam_unexpected_error", {"exception": error}, error=error
        )
