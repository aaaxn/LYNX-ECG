"""Per-beat NeuroKit2 Prominence delineation and delineated PR/QRS/T node masks.

The delineator sees only the preprocessed waveform and the stored global R
anchors (``timeline.beats``); it never sees model outputs. A beat is
*complete* when it has the strictly ordered landmark chain
``p_onset < qrs_onset < r_peak < qrs_offset < t_onset < t_offset``. Completeness
is algorithmic availability, not clinical fiducial accuracy. Every missing or
invalid landmark carries an explicit :class:`DelineationFailure`; nothing is
ever filled from the fixed R-relative windows or another delineator, and
unavailable regions keep their nodes intact (mask ``False``).
"""

from __future__ import annotations

import warnings
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from enum import StrEnum
from typing import Any, Literal

import numpy as np
import torch

from explain.ecg_taxonomy import REGION_ORDER
from explain.region_intervention import RegionNodeMasks, fixed_region_masks
from explain.timeline import Beat, ExamTimeline

__all__ = [
    "LANDMARK_NAMES",
    "PAPER_PROMINENCE_CONFIG",
    "AvailabilityRule",
    "BeatDelineation",
    "DelineationFailure",
    "ExamDelineation",
    "ProminenceConfig",
    "adapt_neurokit_waves",
    "delineate_exam",
    "delineated_region_masks",
    "fixed_common_support_masks",
    "landmarks_array",
]

AvailabilityRule = Literal["beat_complete", "per_region"]

LANDMARK_NAMES: tuple[str, ...] = ("p_onset", "qrs_onset", "qrs_offset", "t_onset", "t_offset")
_NK_KEYS: dict[str, str] = {
    "p_onset": "ECG_P_Onsets",
    "qrs_onset": "ECG_R_Onsets",
    "qrs_offset": "ECG_R_Offsets",
    "t_onset": "ECG_T_Onsets",
    "t_offset": "ECG_T_Offsets",
}


@dataclass(frozen=True)
class ProminenceConfig:
    """NeuroKit2 ``method="prominence"`` interval limits, in milliseconds.

    The defaults are the model-output-blind LYNX v1 paper settings.
    """

    max_qrs_interval: int = 204
    max_pr_interval: int = 500
    max_r_rise_time: int = 200
    typical_st_segment: int = 164
    max_p_basepoint_interval: int = 100
    max_r_basepoint_interval: int = 250
    max_t_basepoint_interval: int = 200

    def __post_init__(self) -> None:
        for name, value in asdict(self).items():
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer (ms), got {value!r}")

    def to_nk_kwargs(self) -> dict[str, int]:
        return asdict(self)


PAPER_PROMINENCE_CONFIG = ProminenceConfig()
"""Model-output-blind settings of the LYNX v1 paper."""


class DelineationFailure(StrEnum):
    """Why a landmark, and therefore a region, is unavailable for one beat."""

    DELINEATOR_ERROR = "delineator_error"

    MISSING_P_ONSET_OUTPUT = "missing_p_onset_output"
    MISSING_QRS_ONSET_OUTPUT = "missing_qrs_onset_output"
    MISSING_QRS_OFFSET_OUTPUT = "missing_qrs_offset_output"
    MISSING_T_ONSET_OUTPUT = "missing_t_onset_output"
    MISSING_T_OFFSET_OUTPUT = "missing_t_offset_output"

    P_ONSET_OUTPUT_LENGTH_MISMATCH = "p_onset_output_length_mismatch"
    QRS_ONSET_OUTPUT_LENGTH_MISMATCH = "qrs_onset_output_length_mismatch"
    QRS_OFFSET_OUTPUT_LENGTH_MISMATCH = "qrs_offset_output_length_mismatch"
    T_ONSET_OUTPUT_LENGTH_MISMATCH = "t_onset_output_length_mismatch"
    T_OFFSET_OUTPUT_LENGTH_MISMATCH = "t_offset_output_length_mismatch"

    MISSING_P_ONSET = "missing_p_onset"
    MISSING_QRS_ONSET = "missing_qrs_onset"
    MISSING_QRS_OFFSET = "missing_qrs_offset"
    MISSING_T_ONSET = "missing_t_onset"
    MISSING_T_OFFSET = "missing_t_offset"

    INVALID_P_ONSET_SAMPLE = "invalid_p_onset_sample"
    INVALID_QRS_ONSET_SAMPLE = "invalid_qrs_onset_sample"
    INVALID_QRS_OFFSET_SAMPLE = "invalid_qrs_offset_sample"
    INVALID_T_ONSET_SAMPLE = "invalid_t_onset_sample"
    INVALID_T_OFFSET_SAMPLE = "invalid_t_offset_sample"

    P_ONSET_OUTSIDE_BEAT = "p_onset_outside_beat"
    QRS_ONSET_OUTSIDE_BEAT = "qrs_onset_outside_beat"
    QRS_OFFSET_OUTSIDE_BEAT = "qrs_offset_outside_beat"
    T_ONSET_OUTSIDE_BEAT = "t_onset_outside_beat"
    T_OFFSET_OUTSIDE_BEAT = "t_offset_outside_beat"

    P_ONSET_NOT_BEFORE_QRS_ONSET = "p_onset_not_before_qrs_onset"
    QRS_ONSET_NOT_BEFORE_R_PEAK = "qrs_onset_not_before_r_peak"
    QRS_OFFSET_NOT_AFTER_R_PEAK = "qrs_offset_not_after_r_peak"
    QRS_OFFSET_NOT_BEFORE_T_ONSET = "qrs_offset_not_before_t_onset"
    T_ONSET_NOT_AFTER_R_PEAK = "t_onset_not_after_r_peak"
    T_ONSET_NOT_BEFORE_T_OFFSET = "t_onset_not_before_t_offset"


_ORDERING_RULES: tuple[tuple[str, str, DelineationFailure], ...] = (
    ("p_onset", "qrs_onset", DelineationFailure.P_ONSET_NOT_BEFORE_QRS_ONSET),
    ("qrs_onset", "r_peak", DelineationFailure.QRS_ONSET_NOT_BEFORE_R_PEAK),
    ("r_peak", "qrs_offset", DelineationFailure.QRS_OFFSET_NOT_AFTER_R_PEAK),
    ("qrs_offset", "t_onset", DelineationFailure.QRS_OFFSET_NOT_BEFORE_T_ONSET),
    ("r_peak", "t_onset", DelineationFailure.T_ONSET_NOT_AFTER_R_PEAK),
    ("t_onset", "t_offset", DelineationFailure.T_ONSET_NOT_BEFORE_T_OFFSET),
)

_REGION_RULES: dict[str, tuple[tuple[str, ...], frozenset[DelineationFailure]]] = {
    "pr": (
        ("p_onset", "qrs_onset"),
        frozenset(
            {
                DelineationFailure.P_ONSET_NOT_BEFORE_QRS_ONSET,
                DelineationFailure.QRS_ONSET_NOT_BEFORE_R_PEAK,
            }
        ),
    ),
    "qrs": (
        ("qrs_onset", "qrs_offset"),
        frozenset(
            {
                DelineationFailure.QRS_ONSET_NOT_BEFORE_R_PEAK,
                DelineationFailure.QRS_OFFSET_NOT_AFTER_R_PEAK,
            }
        ),
    ),
    "t": (
        ("t_onset", "t_offset"),
        frozenset(
            {
                DelineationFailure.T_ONSET_NOT_AFTER_R_PEAK,
                DelineationFailure.T_ONSET_NOT_BEFORE_T_OFFSET,
                DelineationFailure.QRS_OFFSET_NOT_BEFORE_T_ONSET,
            }
        ),
    ),
}


@dataclass(frozen=True)
class BeatDelineation:
    """Delineation of one ``(lead, beat)`` unit; samples are absolute exam samples.

    Landmark fields hold every individually valid landmark (returned, integer,
    inside ``[start_sample, end_sample]``) even when an ordering rule blocks its
    region; the ``*_available`` flags are the authority on what a mask may use.
    """

    lead: int
    beat_index: int
    start_sample: int
    end_sample: int
    r_peak_sample: int
    p_onset: int | None
    qrs_onset: int | None
    qrs_offset: int | None
    t_onset: int | None
    t_offset: int | None
    pr_available: bool
    qrs_available: bool
    t_available: bool
    complete: bool
    failures: tuple[DelineationFailure, ...]

    def region_available(self, region: str) -> bool:
        return {"pr": self.pr_available, "qrs": self.qrs_available, "t": self.t_available}[region]


@dataclass(frozen=True)
class ExamDelineation:
    """All beats of one exam, in ``timeline.beats`` order."""

    exam_id: str
    sampling_rate: int
    beats: tuple[BeatDelineation, ...]

    @property
    def complete_fraction(self) -> float:
        if not self.beats:
            return float("nan")
        return sum(b.complete for b in self.beats) / len(self.beats)

    @property
    def region_availability_fractions(self) -> dict[str, float]:
        if not self.beats:
            return dict.fromkeys(REGION_ORDER, float("nan"))
        n = len(self.beats)
        return {r: sum(b.region_available(r) for b in self.beats) / n for r in REGION_ORDER}

    @property
    def delineator_error_beats(self) -> int:
        return sum(DelineationFailure.DELINEATOR_ERROR in b.failures for b in self.beats)


def _sample_value(raw: Any) -> tuple[int | None, str | None]:
    """Return ``(sample, None)`` or ``(None, "missing" | "invalid")``."""
    if raw is None:
        return None, "missing"
    if isinstance(raw, (bool, np.bool_)):
        return None, "invalid"
    try:
        numeric = float(raw)
    except (TypeError, ValueError):
        return None, "invalid"
    if not np.isfinite(numeric):
        return None, "missing"
    if not numeric.is_integer():
        return None, "invalid"
    return int(numeric), None


def _problem_reason(problem: str, name: str) -> DelineationFailure:
    if problem == "missing":
        return DelineationFailure(f"missing_{name}")
    return DelineationFailure(f"invalid_{name}_sample")


def _build_beat(
    *,
    lead: int,
    beat_index: int,
    start: int,
    end: int,
    r_peak: int,
    landmarks: Mapping[str, int],
    failures: Iterable[DelineationFailure],
) -> BeatDelineation:
    values: dict[str, int | None] = {name: landmarks.get(name) for name in LANDMARK_NAMES}
    values["r_peak"] = r_peak
    reasons = list(failures)
    violated = {
        reason
        for left, right, reason in _ORDERING_RULES
        if (lv := values[left]) is not None and (rv := values[right]) is not None and lv >= rv
    }
    reasons.extend(reason for _, _, reason in _ORDERING_RULES if reason in violated)
    available = {
        region: all(values[name] is not None for name in needed) and violated.isdisjoint(blocking)
        for region, (needed, blocking) in _REGION_RULES.items()
    }
    return BeatDelineation(
        lead=lead,
        beat_index=beat_index,
        start_sample=start,
        end_sample=end,
        r_peak_sample=r_peak,
        p_onset=values["p_onset"],
        qrs_onset=values["qrs_onset"],
        qrs_offset=values["qrs_offset"],
        t_onset=values["t_onset"],
        t_offset=values["t_offset"],
        pr_available=available["pr"],
        qrs_available=available["qrs"],
        t_available=available["t"],
        complete=all(available.values()),
        failures=tuple(reasons),
    )


def _integer_sample(value: float, what: str) -> int:
    if not float(value).is_integer():
        raise ValueError(f"{what} must be an integer exam sample, got {value!r}")
    return int(value)


def adapt_neurokit_waves(waves: Mapping[str, Any], beats: Sequence[Beat]) -> list[BeatDelineation]:
    """Validate NeuroKit wave outputs and align them to one lead's stored beats.

    A missing output key or a per-key length mismatch invalidates that landmark
    for every beat (NeuroKit has no trustworthy positional map then). Other
    failures are recorded per beat. No value is inferred or imputed.
    """
    n_beats = len(beats)
    shared: list[DelineationFailure] = []
    aligned: dict[str, Any] = {}
    for name in LANDMARK_NAMES:
        key = _NK_KEYS[name]
        if key not in waves:
            shared.append(DelineationFailure(f"missing_{name}_output"))
            continue
        values = waves[key]
        try:
            length = len(values)
        except TypeError:
            length = -1
        if length != n_beats:
            shared.append(DelineationFailure(f"{name}_output_length_mismatch"))
            continue
        aligned[name] = values

    out: list[BeatDelineation] = []
    for k, beat in enumerate(beats):
        start = _integer_sample(beat.start, "beat.start")
        end = _integer_sample(beat.end, "beat.end")
        r_peak = _integer_sample(beat.r_peak, "beat.r_peak")
        failures = list(shared)
        landmarks: dict[str, int] = {}
        for name, values in aligned.items():
            sample, problem = _sample_value(values[k])
            if problem is not None:
                failures.append(_problem_reason(problem, name))
            elif sample is not None and not start <= sample <= end:
                failures.append(DelineationFailure(f"{name}_outside_beat"))
            elif sample is not None:
                landmarks[name] = sample
        out.append(
            _build_beat(
                lead=beat.lead,
                beat_index=beat.index,
                start=start,
                end=end,
                r_peak=r_peak,
                landmarks=landmarks,
                failures=failures,
            )
        )
    return out


def _failed_beats(beats: Sequence[Beat]) -> list[BeatDelineation]:
    return [
        _build_beat(
            lead=b.lead,
            beat_index=b.index,
            start=_integer_sample(b.start, "beat.start"),
            end=_integer_sample(b.end, "beat.end"),
            r_peak=_integer_sample(b.r_peak, "beat.r_peak"),
            landmarks={},
            failures=(DelineationFailure.DELINEATOR_ERROR,),
        )
        for b in beats
    ]


def _lead_groups(timeline: ExamTimeline) -> list[list[int]]:
    groups: list[list[int]] = []
    for i, beat in enumerate(timeline.beats):
        if groups and timeline.beats[groups[-1][0]].lead == beat.lead:
            groups[-1].append(i)
        else:
            groups.append([i])
    return groups


def delineate_exam(
    signal: np.ndarray,
    sampling_rate: int,
    timeline: ExamTimeline,
    *,
    exam_id: str = "",
    config: ProminenceConfig = PAPER_PROMINENCE_CONFIG,
) -> ExamDelineation:
    """Delineate every ``(lead, beat)`` of ``timeline`` on ``signal`` ``[n_leads, n_samples]``.

    Each lead is delineated once with all its stored R anchors. Leads whose
    stored polarity is ``-1`` are negated first (Prominence looks for a positive
    R wave); sample indices do not move.
    """
    import neurokit2 as nk

    values = np.asarray(signal)
    if values.ndim != 2:
        raise ValueError(f"signal must be [n_leads, n_samples], got shape {values.shape}")
    if not np.issubdtype(values.dtype, np.number) or not np.isfinite(values).all():
        raise ValueError("signal must be finite and numeric")
    if float(sampling_rate) != float(timeline.fs):
        raise ValueError(f"sampling_rate {sampling_rate} != timeline.fs {timeline.fs}")
    n_leads, n_samples = values.shape
    kwargs = config.to_nk_kwargs()

    prominence_fn = nk.ecg_delineate.__globals__.get("_prominence_ecg_delineator")
    if prominence_fn is None:
        warnings.warn(
            "neurokit2._prominence_ecg_delineator is unavailable; falling back to "
            "nk.ecg_delineate, which drops landmarks at sample 0",
            RuntimeWarning,
            stacklevel=2,
        )
    out: list[BeatDelineation | None] = [None] * len(timeline.beats)
    for group in _lead_groups(timeline):
        beats = [timeline.beats[i] for i in group]
        lead, polarity = beats[0].lead, beats[0].polarity
        if not 0 <= lead < n_leads:
            raise ValueError(f"beat lead {lead} outside signal leads [0, {n_leads})")
        if polarity not in (-1, 1) or any(b.polarity != polarity for b in beats):
            raise ValueError(f"lead {lead} needs one stored polarity in {{-1, +1}}")
        peaks = np.array([_integer_sample(b.r_peak, "beat.r_peak") for b in beats])
        if np.any(peaks < 0) or np.any(peaks >= n_samples) or np.any(np.diff(peaks) <= 0):
            raise ValueError(f"lead {lead}: stored R peaks must be increasing and inside signal")
        lead_signal = np.asarray(values[lead], dtype=np.float64)
        prepared = -lead_signal if polarity == -1 else lead_signal
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                if prominence_fn is not None:
                    waves = prominence_fn(
                        prepared,
                        rpeaks=peaks,
                        sampling_rate=int(sampling_rate),
                        **kwargs,
                    )
                    for seq in waves.values():
                        if seq and seq[-1] >= n_samples:
                            seq[-1] = np.nan
                else:
                    _signals, waves = nk.ecg_delineate(
                        prepared,
                        rpeaks=peaks,
                        sampling_rate=int(sampling_rate),
                        method="prominence",
                        check=False,
                        **kwargs,
                    )
            delineated = adapt_neurokit_waves(waves, beats)
        except Exception:
            delineated = _failed_beats(beats)
        for i, beat in zip(group, delineated, strict=True):
            out[i] = beat

    return ExamDelineation(
        exam_id=exam_id,
        sampling_rate=int(sampling_rate),
        beats=tuple(b for b in out if b is not None),
    )


def _check_alignment(delineation: ExamDelineation, timeline: ExamTimeline) -> None:
    if len(delineation.beats) != len(timeline.beats):
        raise ValueError(
            f"delineation has {len(delineation.beats)} beats, timeline has {len(timeline.beats)}"
        )
    for d, b in zip(delineation.beats, timeline.beats, strict=True):
        if (d.lead, d.beat_index, d.r_peak_sample, d.start_sample, d.end_sample) != (
            b.lead,
            b.index,
            b.r_peak,
            b.start,
            b.end,
        ):
            raise ValueError(
                f"delineation beat (lead={d.lead}, beat={d.beat_index}) does not match "
                f"timeline beat (lead={b.lead}, beat={b.index})"
            )


def _unit_available(beat: BeatDelineation, region: str, rule: AvailabilityRule) -> bool:
    if rule == "beat_complete":
        return beat.complete
    if rule == "per_region":
        return beat.region_available(region)
    raise ValueError(f"rule must be 'beat_complete' or 'per_region', got {rule!r}")


def _to_masks(parts: dict[str, list[np.ndarray]], device: torch.device | str) -> RegionNodeMasks:
    tensors = {
        region: torch.from_numpy(np.concatenate(chunks).astype(bool)).to(device)
        if chunks
        else torch.zeros(0, dtype=torch.bool, device=device)
        for region, chunks in parts.items()
    }
    return RegionNodeMasks(pr=tensors["pr"], qrs=tensors["qrs"], t=tensors["t"])


def delineated_region_masks(
    delineation: ExamDelineation,
    timeline: ExamTimeline,
    *,
    rule: AvailabilityRule = "beat_complete",
    device: torch.device | str = "cpu",
) -> RegionNodeMasks:
    """Disjoint ``[N]`` PR/QRS/T node masks in :func:`explain.timeline.to_data` order.

    For an available unit, with node exam sample ``s = beat.start + node_pos``:
    PR is ``p_onset <= s < qrs_onset``, QRS is ``qrs_onset <= s <= qrs_offset``
    (the shared PR/QRS boundary belongs to QRS), and T is
    ``t_onset <= s <= t_offset``. Unavailable units stay ``False``.
    """
    _check_alignment(delineation, timeline)
    parts: dict[str, list[np.ndarray]] = {region: [] for region in REGION_ORDER}
    for d, beat in zip(delineation.beats, timeline.beats, strict=True):
        s = beat.start + np.asarray(beat.node_pos, dtype=np.float64)
        empty = np.zeros(s.shape, dtype=bool)
        spans = {
            "pr": (d.p_onset, d.qrs_onset, False),
            "qrs": (d.qrs_onset, d.qrs_offset, True),
            "t": (d.t_onset, d.t_offset, True),
        }
        for region, (lo, hi, closed) in spans.items():
            if not _unit_available(d, region, rule) or lo is None or hi is None:
                parts[region].append(empty)
                continue
            parts[region].append((s >= lo) & ((s <= hi) if closed else (s < hi)))
    return _to_masks(parts, device)


def fixed_common_support_masks(
    delineation: ExamDelineation,
    timeline: ExamTimeline,
    node_rpeak_t: torch.Tensor,
    *,
    rule: AvailabilityRule = "beat_complete",
) -> RegionNodeMasks:
    """Fixed R-relative window masks restricted to the delineated masks' available units."""
    _check_alignment(delineation, timeline)
    counts = [int(np.asarray(b.node_pos).size) for b in timeline.beats]
    if node_rpeak_t.shape != (sum(counts),):
        raise ValueError(
            f"node_rpeak_t must have shape ({sum(counts)},), got {tuple(node_rpeak_t.shape)}"
        )
    fixed = fixed_region_masks(node_rpeak_t)
    out: dict[str, torch.Tensor] = {}
    for region in REGION_ORDER:
        unit = np.array([_unit_available(d, region, rule) for d in delineation.beats], dtype=bool)
        support = torch.from_numpy(np.repeat(unit, counts)).to(node_rpeak_t.device)
        out[region] = getattr(fixed, region) & support
    return RegionNodeMasks(pr=out["pr"], qrs=out["qrs"], t=out["t"])


_LANDMARK_REGIONS: dict[str, tuple[str, ...]] = {
    "p_onset": ("pr",),
    "qrs_onset": ("pr", "qrs"),
    "qrs_offset": ("qrs",),
    "t_onset": ("t",),
    "t_offset": ("t",),
}


def landmarks_array(
    delineation: ExamDelineation,
    timeline: ExamTimeline,
    *,
    rule: AvailabilityRule = "per_region",
) -> np.ndarray:
    """Return ``[n_beats, 5]`` float64 beat-local landmark offsets from ``beat.start``.

    Columns follow :data:`LANDMARK_NAMES`. Under ``per_region`` a landmark is
    reported whenever any region that uses it is available; under
    ``beat_complete`` all five landmarks are reported only on complete beats.
    """
    _check_alignment(delineation, timeline)
    if rule not in ("beat_complete", "per_region"):
        raise ValueError(f"rule must be 'beat_complete' or 'per_region', got {rule!r}")
    out = np.full((len(timeline.beats), len(LANDMARK_NAMES)), np.nan, dtype=np.float64)
    for row, (d, beat) in enumerate(zip(delineation.beats, timeline.beats, strict=True)):
        if rule == "beat_complete" and not d.complete:
            continue
        for col, name in enumerate(LANDMARK_NAMES):
            value = getattr(d, name)
            if value is not None and any(
                _unit_available(d, r, rule) for r in _LANDMARK_REGIONS[name]
            ):
                out[row, col] = float(value) - float(beat.start)
    return out
