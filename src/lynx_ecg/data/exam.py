"""Per-exam global 3D-VCG beat segmentation and VW-PIP node reduction."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from lynx_ecg.config.dataset import DatasetConfig, QCConfig
from lynx_ecg.data import rpeaks
from lynx_ecg.data.filtering import apply_bandpass, cached_bandpass_sos, sosfiltfilt_padlen
from lynx_ecg.data.labels import validate_label_definition, validate_labels
from lynx_ecg.data.normalization import DegenerateAmplitudeError, p95_lead_median_scale
from lynx_ecg.data.records import ExamMetadata, ExamResult, GraphExamBatch, SkipEvent
from lynx_ecg.data.reduction import reduce_lead_beats
from lynx_ecg.data.resampling import resample_signal
from lynx_ecg.data.sources import ExamSample
from lynx_ecg.data.visibility import visibility_edge_counts

_BEAT_QC_REASONS = {
    rpeaks.BEAT_TOO_FEW_SAMPLES: "beat_too_few_samples",
    rpeaks.BEAT_DURATION_OUT_OF_RANGE: "beat_duration_out_of_range",
    rpeaks.BEAT_ANCHOR_OUT_OF_BOUNDS: "beat_anchor_out_of_bounds",
    rpeaks.BEAT_SPAN_OVERFLOW: "beat_span_overflow",
}


class SignalTooShortError(ValueError):
    pass


@dataclass(frozen=True)
class SegmentedExam:
    """A preprocessed exam and the samples where each beat starts, ends and peaks."""

    signal: np.ndarray
    lead_finite: np.ndarray
    sampling_rate: int
    scale: float
    starts: np.ndarray
    ends: np.ndarray
    peaks: np.ndarray
    skips: list[SkipEvent]


def _skip_exam(
    exam_id: str, reason: str, details: dict[str, Any], skips: Sequence[SkipEvent] = (), **kw: Any
) -> ExamResult:
    all_skips = [*skips, SkipEvent("exam", reason, details, exam_id=exam_id)]
    return ExamResult(exam_id, False, skips=all_skips, **kw)


def _unusable_lead(exam_id: str, lead: int, lead_finite: np.ndarray) -> SkipEvent | None:
    if not 0 <= lead < lead_finite.size:
        info = {"signal_leads": lead_finite.size}
        return SkipEvent("lead", "lead_index_out_of_bounds", info, exam_id, lead)
    if not lead_finite[lead]:
        return SkipEvent("lead", "lead_non_finite", {}, exam_id, lead)
    return None


def prepare_signal(
    raw: np.ndarray,
    sampling_rate: int,
    *,
    graph_leads: Sequence[int],
    signal_filter: tuple[float, float, int] | None = None,
    resample_to_hz: int | None = None,
    normalize: bool = False,
) -> tuple[np.ndarray, np.ndarray, int, float]:
    """Filter, resample, and optionally p95-normalize a ``[n_leads, n_samples]`` signal."""
    if raw.ndim != 2:
        raise ValueError(f"signal must be [n_leads, n_samples], got shape {raw.shape}")
    n_leads, n_samples = raw.shape
    lead_finite = np.all(np.isfinite(raw), axis=1)
    finite_idx = np.flatnonzero(lead_finite)
    fs = int(sampling_rate)
    if finite_idx.size == 0:
        out_fs = int(resample_to_hz) if resample_to_hz is not None else fs
        out_n = round(n_samples * out_fs / fs) if out_fs != fs else n_samples
        return np.zeros((n_leads, max(out_n, 1)), np.float32), lead_finite, out_fs, 1.0

    block = np.ascontiguousarray(raw[finite_idx], dtype=np.float32)
    if signal_filter is not None:
        hp, lp, order = signal_filter
        sos = cached_bandpass_sos(sampling_rate=fs, highpass_hz=hp, lowpass_hz=lp, order=order)
        if block.shape[1] <= (padlen := sosfiltfilt_padlen(sos)):
            raise SignalTooShortError(f"signal length {block.shape[1]} <= filter padlen {padlen}")
        block = apply_bandpass(block, sos=sos)
    if resample_to_hz is not None and resample_to_hz != fs:
        block, fs = resample_signal(block, fs, resample_to_hz), int(resample_to_hz)

    signal = np.zeros((n_leads, block.shape[1]), dtype=np.float32)
    signal[finite_idx] = block
    lead_finite &= np.all(np.isfinite(signal), axis=1)
    signal[~lead_finite] = 0.0
    exam_scale = 1.0
    finite_cfg = [i for i in graph_leads if 0 <= i < n_leads and lead_finite[i]]
    if normalize and finite_cfg and (scale := p95_lead_median_scale(signal, finite_cfg)):
        exam_scale = scale
        signal[lead_finite] = (signal[lead_finite] / scale).astype(np.float32, copy=False)
        lead_finite &= np.all(np.isfinite(signal), axis=1)
        signal[~lead_finite] = 0.0
    return signal, lead_finite, fs, exam_scale


def stabilize_gapless_beats(
    peaks: np.ndarray, n_samples: int, fs: int, qc: QCConfig, post_r_fraction: float, exam_id: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[SkipEvent]]:
    cur, orig = np.ascontiguousarray(peaks, np.int64), np.arange(peaks.size, dtype=np.int64)
    skips: list[SkipEvent] = []
    min_rr, max_rr = qc.beat_rr_range_seconds
    min_s, skip_bnd = qc.min_samples_per_beat, qc.skip_duration_check_for_boundary_beats
    hi_pri = (rpeaks.BEAT_SPAN_OVERFLOW, rpeaks.BEAT_ANCHOR_OUT_OF_BOUNDS)
    while cur.size >= qc.min_valid_beats_per_lead:
        starts, ends, boundary, status = rpeaks.global_beat_spans(
            cur, n_samples, fs, post_r_fraction, min_rr, max_rr, min_s, skip_bnd
        )
        bad = np.flatnonzero(status != rpeaks.BEAT_KEPT)
        if bad.size == 0:
            return starts, ends, cur, skips
        worst = min(
            bad.tolist(), key=lambda b: (int(status[b]) not in hi_pri, int(ends[b] - starts[b]))
        )
        s, e = int(starts[worst]), int(ends[worst])
        details = {
            "boundary_type": int(boundary[worst]),
            "duration_sec": float((e - s + 1) / float(fs)),
            "start_sample": s,
            "end_sample": e,
            "r_peak_sample": int(cur[worst]),
        }
        reason = _BEAT_QC_REASONS.get(int(status[worst]), "beat_rejected")
        skips.append(SkipEvent("beat", reason, details, exam_id, -1, int(orig[worst])))
        cur, orig = np.delete(cur, worst), np.delete(orig, worst)
    empty = np.empty(0, dtype=np.int64)
    return empty, empty, empty, skips


def segment_exam(
    raw: np.ndarray,
    sampling_rate: int,
    *,
    exam_id: str,
    graph_leads: Sequence[int],
    qc: QCConfig,
    post_r_fraction: float = 0.5,
    signal_filter: tuple[float, float, int] | None = None,
    resample_to_hz: int | None = None,
    normalize: bool = False,
) -> SegmentedExam | ExamResult:
    """Preprocess an exam and segment it into gapless beats, or return a skipped ``ExamResult``."""
    sig, finite, fs, scale = prepare_signal(
        raw,
        sampling_rate,
        graph_leads=graph_leads,
        signal_filter=signal_filter,
        resample_to_hz=resample_to_hz,
        normalize=normalize,
    )
    unusable = [e for lead in graph_leads if (e := _unusable_lead(exam_id, lead, finite))]
    if (usable := len(graph_leads) - len(unusable)) < qc.min_valid_leads_per_exam:
        info = {"valid_leads": usable, "min_valid_leads_per_exam": qc.min_valid_leads_per_exam}
        return _skip_exam(
            exam_id, "exam_no_valid_leads", info, unusable, n_leads_seen=len(graph_leads)
        )
    raw_peaks = rpeaks.detect_global_vcg_peaks(
        sig,
        graph_leads,
        sampling_rate=fs,
        min_count=qc.rpeak_min_count,
        hr_range_bpm=qc.rpeak_hr_range_bpm,
        valid_lead_mask=finite,
    )
    if isinstance(raw_peaks, rpeaks.GlobalRPeakFailure):
        return _skip_exam(exam_id, raw_peaks.reason, dict(raw_peaks.details))
    starts, ends, peaks, skips = stabilize_gapless_beats(
        raw_peaks, sig.shape[1], fs, qc, post_r_fraction, exam_id
    )
    if peaks.size < qc.min_valid_beats_per_lead:
        info = {
            "valid_beats": peaks.size,
            "min_valid_beats_per_lead": qc.min_valid_beats_per_lead,
            "candidate_beats": raw_peaks.size,
        }
        return _skip_exam(exam_id, "too_few_valid_beats", info, skips)
    return SegmentedExam(sig, finite, fs, scale, starts, ends, peaks, skips)


def _build_exam(sample: ExamSample, config: DatasetConfig) -> ExamResult:
    exam_id, qc = sample.exam_id, config.qc
    vw, sf = config.node_reduction.vw_pip, config.signal_filter
    filt = (sf.highpass_hz, sf.lowpass_hz, sf.order) if sf else None
    seg = segment_exam(
        sample.signal,
        sample.sampling_rate,
        exam_id=exam_id,
        graph_leads=config.graph_leads,
        qc=qc,
        post_r_fraction=config.rpeak_detection.post_r_fraction,
        signal_filter=filt,
        resample_to_hz=config.resample_to_hz,
        normalize=config.amplitude_normalization is not None,
    )
    if isinstance(seg, ExamResult):
        return seg
    signal, fs, skips = seg.signal, seg.sampling_rate, seg.skips
    starts, ends, peaks = seg.starts, seg.ends, seg.peaks
    if int(ends.max()) > 0xFFFFFFFF:
        raise ValueError(f"Exam {exam_id!r} end sample exceeds uint32")

    min_beats = qc.min_valid_beats_per_lead
    max_gap = max(1, round(vw.max_gap_ms * fs / 1000.0)) if vw.max_gap_ms is not None else -1
    lead_mask, lead_pol = 0, np.zeros(len(config.graph_leads), dtype=np.int8)
    counts_parts, t_parts, y_parts = [], [], []
    is_l2, q_scale = vw.metric == "l2", config.graph.amplitude_quant_scale
    for pos, lead_i in enumerate(config.graph_leads):
        if (event := _unusable_lead(exam_id, lead_i, seg.lead_finite)) is not None:
            skips.append(event)
            continue
        lsig = np.ascontiguousarray(signal[lead_i], dtype=np.float32)
        non_flat, pol = rpeaks.lead_non_flat_and_polarity(
            lsig, starts, ends, peaks, fs, min_beats, qc.beat_min_amplitude
        )
        if non_flat < min_beats:
            info = {"non_flat_beats": int(non_flat), "min_valid_beats_per_lead": min_beats}
            skips.append(SkipEvent("lead", "lead_flat_amplitude", info, exam_id, lead_i))
            continue
        c_u16, t_u16, y_i16 = reduce_lead_beats(
            lsig,
            starts,
            ends,
            peaks,
            fs,
            vw.target_nodes,
            vw.pip_steps,
            is_l2,
            vw.protect_p_t,
            max_gap,
            q_scale,
        )
        lead_mask |= 1 << pos
        lead_pol[pos] = np.int8(pol)
        counts_parts.append(c_u16)
        t_parts.append(t_u16)
        y_parts.append(y_i16)

    n_seen, n_kept = len(config.graph_leads), len(counts_parts)
    if n_kept < qc.min_valid_leads_per_exam:
        info = {"valid_leads": n_kept, "min_valid_leads_per_exam": qc.min_valid_leads_per_exam}
        return _skip_exam(
            exam_id,
            "exam_no_valid_leads",
            info,
            skips,
            n_leads_seen=n_seen,
            n_leads_kept=n_kept,
            n_beats_kept=n_kept * peaks.size,
        )

    n_nodes = np.concatenate(counts_parts)
    node_t, node_y = np.concatenate(t_parts), np.concatenate(y_parts)
    node_ptr = np.concatenate(([0], np.cumsum(n_nodes, dtype=np.int64)))
    total_edges = int(np.sum(visibility_edge_counts(node_t, node_y, node_ptr), dtype=np.int64))
    if total_edges > 0xFFFFFFFF:
        raise ValueError(f"Exam {exam_id!r} edge count {total_edges} exceeds uint32")

    meta = ExamMetadata(
        exam_id=exam_id,
        patient_id=sample.patient_id,
        strat_fold=int(sample.strat_fold),
        labels=sample.labels,
        label_names=sample.label_names,
        label_taxonomy=sample.label_taxonomy,
        source_sampling_rate=int(sample.sampling_rate),
    )
    batch = GraphExamBatch(
        exam_scale=np.array([seg.scale], np.float32),
        exam_lead_mask=np.array([lead_mask], np.uint16),
        exam_lead_polarity=lead_pol.reshape(1, n_seen),
        exam_n_edges=np.array([total_edges], np.uint32),
        beats_per_exam=np.array([peaks.size], np.int64),
        graphs_per_exam=np.array([n_nodes.size], np.int64),
        nodes_per_exam=np.array([node_t.size], np.int64),
        beat_start=starts.astype(np.uint32),
        beat_end=ends.astype(np.uint32),
        beat_rpeak=peaks.astype(np.uint32),
        graph_n_nodes=n_nodes,
        node_t_sample=node_t,
        node_y_q=node_y,
    )
    return ExamResult(exam_id, True, meta, batch, skips, n_seen, n_kept, n_kept * peaks.size)


def process_exam(exam_sample: ExamSample, config: DatasetConfig) -> ExamResult:
    """Process one raw native-rate exam into packed beat-graph arrays."""
    names, tax = validate_label_definition(
        exam_sample.label_names, exam_sample.label_taxonomy, context=f"exam {exam_sample.exam_id}"
    )
    labels = validate_labels(
        exam_sample.labels, shape=(len(names),), context=f"exam {exam_sample.exam_id} labels"
    )
    sample = replace(exam_sample, labels=labels, label_names=names, label_taxonomy=tax)
    try:
        return _build_exam(sample, config)
    except DegenerateAmplitudeError as exc:
        return _skip_exam(sample.exam_id, "amplitude_norm_zero_scale", {"message": str(exc)})
    except SignalTooShortError as exc:
        return _skip_exam(sample.exam_id, "signal_too_short_for_filter", {"message": str(exc)})
    except Exception as exc:
        return _skip_exam(
            sample.exam_id, "exam_unexpected_error", {"exception": repr(exc)}, error=repr(exc)
        )
