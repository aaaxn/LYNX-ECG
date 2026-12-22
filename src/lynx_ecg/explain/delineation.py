"""Per-beat NeuroKit2 Prominence delineation and the PR/QRS/T node masks it gives.

The delineator sees only the preprocessed waveform and the stored R peaks, never model outputs.
Nothing is filled in from the fixed windows: a region without its landmarks keeps its nodes.
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import torch
from neurokit2.ecg.ecg_delineate import _prominence_ecg_delineator

from lynx_ecg.explain.regions import REGION_ORDER
from lynx_ecg.explain.timeline import LANDMARK_NAMES, Beat, ExamTimeline, lead_groups

# "beat_complete" uses only beats with all three regions, "per_region" every available region.
AvailabilityRule = Literal["beat_complete", "per_region"]

# Interval limits in milliseconds, fixed before any model output was seen.
PROMINENCE_LIMITS_MS = {
    "max_qrs_interval": 204,
    "max_pr_interval": 500,
    "max_r_rise_time": 200,
    "typical_st_segment": 164,
    "max_p_basepoint_interval": 100,
    "max_r_basepoint_interval": 250,
    "max_t_basepoint_interval": 200,
}
_NEUROKIT_KEYS = (
    "ECG_P_Onsets",
    "ECG_R_Onsets",
    "ECG_R_Offsets",
    "ECG_T_Onsets",
    "ECG_T_Offsets",
)
# Per region: the landmarks it spans, and the orderings that invalidate it.
_P, _QRS_ON, _QRS_OFF, _T_ON, _T_OFF, _R = range(6)
_REGION_RULES = {
    "pr": ((_P, _QRS_ON), ((_P, _QRS_ON), (_QRS_ON, _R))),
    "qrs": ((_QRS_ON, _QRS_OFF), ((_QRS_ON, _R), (_R, _QRS_OFF))),
    "t": ((_T_ON, _T_OFF), ((_R, _T_ON), (_T_ON, _T_OFF), (_QRS_OFF, _T_ON))),
}


@dataclass(frozen=True)
class ExamDelineation:
    """Landmarks of every beat, in ``timeline.beats`` order.

    ``marks`` ``[B, 5]`` are exam samples (:data:`LANDMARK_NAMES`, NaN when missing or outside
    the beat); ``available`` ``[B, 3]`` says which of PR, QRS and T may be used.
    """

    marks: np.ndarray
    available: np.ndarray
    delineator_failed: np.ndarray

    @property
    def complete_fraction(self) -> float:
        return float(self.available.all(axis=1).sum()) / len(self.available)

    @property
    def region_availability_fractions(self) -> dict[str, float]:
        counts = self.available.sum(axis=0)
        return {r: int(counts[i]) / len(self.available) for i, r in enumerate(REGION_ORDER)}

    @property
    def delineator_error_beats(self) -> int:
        return int(self.delineator_failed.sum())

    def usable(self, rule: AvailabilityRule) -> np.ndarray:
        if rule == "beat_complete":
            return np.repeat(self.available.all(axis=1)[:, None], 3, axis=1)
        return self.available


def landmarks_of_waves(waves: Mapping[str, Any], beats: Sequence[Beat]) -> np.ndarray:
    """``[B, 5]`` landmarks of one lead's NeuroKit output, NaN for every untrustworthy value.

    A missing key or a length mismatch leaves no positional map, so it drops that landmark for
    all beats; a value must be an integer sample inside its beat.
    """
    marks = np.full((len(beats), len(LANDMARK_NAMES)), np.nan)
    for column, key in enumerate(_NEUROKIT_KEYS):
        values = waves.get(key)
        if values is None or len(values) != len(beats):
            continue
        for k, (value, beat) in enumerate(zip(values, beats, strict=True)):
            sample = np.nan if value is None else float(value)
            if sample.is_integer() and beat.start <= sample <= beat.end:
                marks[k, column] = sample
    return marks


def regions_available(marks: np.ndarray, beats: Sequence[Beat]) -> np.ndarray:
    """``[B, 3]``: both landmarks of a region exist and no ordering rule of it is broken."""
    points = np.column_stack([marks, [b.r_peak for b in beats]])
    columns = []
    for needed, orderings in _REGION_RULES.values():
        ok = np.isfinite(points[:, needed]).all(axis=1)
        for left, right in orderings:
            ok &= ~(points[:, left] >= points[:, right])
        columns.append(ok)
    return np.stack(columns, axis=1)


def delineate_exam(signal: np.ndarray, timeline: ExamTimeline) -> ExamDelineation:
    """Delineate every beat of ``timeline`` on ``signal`` ``[n_leads, n_samples]``.

    Each lead is delineated once with all its R peaks, negated first if its stored polarity is
    ``-1`` because Prominence looks for a positive R wave.
    """
    marks = np.full((len(timeline.beats), len(LANDMARK_NAMES)), np.nan)
    failed = np.zeros(len(timeline.beats), dtype=bool)
    for idx in lead_groups(timeline).values():
        beats = [timeline.beats[k] for k in idx]
        lead = np.asarray(signal[beats[0].lead], dtype=np.float64)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                waves = _prominence_ecg_delineator(
                    -lead if beats[0].polarity == -1 else lead,
                    rpeaks=np.array([int(b.r_peak) for b in beats]),
                    sampling_rate=int(timeline.fs),
                    **PROMINENCE_LIMITS_MS,
                )
                for values in waves.values():
                    if values and values[-1] >= signal.shape[1]:
                        values[-1] = np.nan
            marks[idx] = landmarks_of_waves(waves, beats)
        except Exception:
            failed[idx] = True
    return ExamDelineation(marks, regions_available(marks, timeline.beats), failed)


def delineated_region_masks(
    delineation: ExamDelineation,
    timeline: ExamTimeline,
    rule: AvailabilityRule,
    device: torch.device | str = "cpu",
) -> dict[str, torch.Tensor]:
    """Disjoint PR, QRS and T node masks, in the node order of the model inputs.

    PR is ``p_onset <= s < qrs_onset``, QRS is ``qrs_onset <= s <= qrs_offset`` and T is
    ``t_onset <= s <= t_offset``; unusable regions stay ``False``.
    """
    counts = [b.node_pos.size for b in timeline.beats]
    samples = np.concatenate([b.start + b.node_pos for b in timeline.beats])
    usable = delineation.usable(rule)
    masks: dict[str, torch.Tensor] = {}
    for i, (region, (spanned, _)) in enumerate(_REGION_RULES.items()):
        lo, hi = (np.repeat(delineation.marks[:, c], counts) for c in spanned)
        below = samples < hi if region == "pr" else samples <= hi
        mask = np.repeat(usable[:, i], counts) & (samples >= lo) & below
        masks[region] = torch.from_numpy(mask).to(device)
    return masks


def fixed_common_support_masks(
    delineation: ExamDelineation,
    timeline: ExamTimeline,
    fixed: dict[str, torch.Tensor],
    rule: AvailabilityRule,
) -> dict[str, torch.Tensor]:
    """Fixed-window masks restricted to the beats the delineated masks can use."""
    counts = [b.node_pos.size for b in timeline.beats]
    usable = np.repeat(delineation.usable(rule), counts, axis=0)
    return {
        region: mask & torch.from_numpy(usable[:, i].copy()).to(mask.device)
        for i, (region, mask) in enumerate(fixed.items())
    }


def landmarks_array(
    delineation: ExamDelineation, timeline: ExamTimeline, rule: AvailabilityRule
) -> np.ndarray:
    """``[B, 5]`` landmark offsets from each beat's start.

    A landmark is reported when a region that uses it is usable; under ``beat_complete`` that
    means all five on complete beats and none elsewhere.
    """
    usable = delineation.usable(rule)
    out = delineation.marks - np.array([b.start for b in timeline.beats])[:, None]
    used = np.zeros(out.shape, dtype=bool)
    for i, (spanned, _) in enumerate(_REGION_RULES.values()):
        used[:, spanned] |= usable[:, i : i + 1]
    out[~used] = np.nan
    return out
