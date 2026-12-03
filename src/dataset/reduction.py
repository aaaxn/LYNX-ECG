"""Node-reduction strategies.

Each reduction *method* is a :class:`BeatReducer` that owns everything
method-specific: any lead-level pre-pass (e.g. the turning_points lowpass),
the per-beat selection, the output QC contract, the node-amplitude source, and
the filename token. The builder drives a single reducer uniformly, so a new
method is added by writing one class and registering it in :func:`build_reducer`,
not by threading ``if method == ...`` branches through the build pipeline, QC,
and filename derivation.

The selection algorithms themselves live in :mod:`dataset.reducers`; the
strategies here only wire them to config, the lead pre-pass, and QC.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

from config.models import NodeReductionConfig
from dataset.qc import QcContract
from dataset.reducers import (
    reduce_median_pool,
    reduce_none,
    reduce_pip_anchored,
    reduce_turning_points,
    reduce_uniform,
)


@dataclass(frozen=True)
class LeadPrep:
    """Lead-level precomputation shared by every beat of one lead.

    ``filtered`` is the full-lead filtered signal (turning_points lowpass), or
    ``None`` when the reducer needs no pre-pass. ``max_gap_samples`` is the
    resolved gap-fill threshold in samples, or ``None``.
    """

    filtered: np.ndarray | None = None
    max_gap_samples: int | None = None


@dataclass(frozen=True)
class LeadRejected:
    """A lead the reducer cannot process (e.g. too short to filter).

    ``reason`` is a canonical skip name (see :mod:`dataset.qc`); ``details`` is
    attached to the resulting lead-level ``SkipEvent``.
    """

    reason: str
    details: dict[str, int]


@dataclass(frozen=True)
class Beat:
    """Per-beat input to a reducer.

    ``seg`` is the raw beat segment; ``filtered_seg`` is the corresponding slice
    of :attr:`LeadPrep.filtered` (``None`` when no pre-pass ran).
    ``r_peak_local_idx`` is the R-peak position within the beat;
    ``max_gap_samples`` carries :attr:`LeadPrep.max_gap_samples` to the
    selection.
    """

    seg: np.ndarray
    r_peak_local_idx: int
    filtered_seg: np.ndarray | None = None
    max_gap_samples: int | None = None


class BeatReducer(ABC):
    """A node-reduction method. Stateless across leads; built once per build."""

    @property
    @abstractmethod
    def filename_token(self) -> str:
        """The reducer's token in the dataset filename (e.g. ``k30``, ``kall``)."""

    def prepare_lead(self, lead_signal: np.ndarray, sampling_rate: int) -> LeadPrep | LeadRejected:
        return LeadPrep()

    @abstractmethod
    def select(self, beat: Beat) -> np.ndarray:
        """Return the selected local node indices ``[int64]`` for one beat."""

    @abstractmethod
    def qc_contract(self, beat: Beat) -> QcContract:
        """The output contract the validator enforces for this beat."""

    def node_amplitude(self, beat: Beat, selected: np.ndarray) -> np.ndarray:
        return beat.seg[selected].astype(np.float32, copy=False)


class NoneReducer(BeatReducer):
    @property
    def filename_token(self) -> str:
        return "kall"

    def select(self, beat: Beat) -> np.ndarray:
        return reduce_none(beat.seg)

    def qc_contract(self, beat: Beat) -> QcContract:
        return QcContract(expected_count=int(beat.seg.shape[0]))


class _FixedCountReducer(BeatReducer):
    def __init__(self, target_nodes: int) -> None:
        self.target_nodes = target_nodes

    @property
    def filename_token(self) -> str:
        return f"k{self.target_nodes}"

    def qc_contract(self, beat: Beat) -> QcContract:
        n = int(beat.seg.shape[0])
        return QcContract(expected_count=min(self.target_nodes, n))


class UniformReducer(_FixedCountReducer):
    def select(self, beat: Beat) -> np.ndarray:
        return reduce_uniform(beat.seg, self.target_nodes)


class MedianPoolReducer(_FixedCountReducer):
    def select(self, beat: Beat) -> np.ndarray:
        return reduce_median_pool(beat.seg, self.target_nodes)


class PipAnchoredReducer(BeatReducer):
    """PIP selection with ``[start, r_peak, end]`` anchors preserved."""

    def __init__(self, target_nodes: int, *, normalize_distance_axes: bool) -> None:
        self.target_nodes = target_nodes
        self.normalize_distance_axes = normalize_distance_axes

    @property
    def filename_token(self) -> str:
        return f"k{self.target_nodes}"

    def select(self, beat: Beat) -> np.ndarray:
        return reduce_pip_anchored(
            beat.seg,
            self.target_nodes,
            beat.r_peak_local_idx,
            normalize_distance_axes=self.normalize_distance_axes,
        )

    def qc_contract(self, beat: Beat) -> QcContract:
        n = int(beat.seg.shape[0])
        return QcContract(
            expected_count=min(self.target_nodes, n),
            anchors=(0, beat.r_peak_local_idx, n - 1),
        )


class TurningPointsReducer(BeatReducer):
    """Local extrema of a lowpass-filtered signal; variable node count."""

    def __init__(
        self, *, cutoff_hz: float, amplitude_source: str, max_gap_ms: float | None
    ) -> None:
        self.cutoff_hz = cutoff_hz
        self.amplitude_source = amplitude_source
        self.max_gap_ms = max_gap_ms

    @property
    def filename_token(self) -> str:
        token = f"{self.cutoff_hz:g}hz-{self.amplitude_source}"
        if self.max_gap_ms is not None:
            token += f"-mgap{self.max_gap_ms:g}ms"
        return token

    def prepare_lead(self, lead_signal: np.ndarray, sampling_rate: int) -> LeadPrep | LeadRejected:
        from scipy.signal import sosfiltfilt

        from dataset.filtering import cached_lowpass_sos

        sos = cached_lowpass_sos(sampling_rate=int(sampling_rate), cutoff_hz=float(self.cutoff_hz))
        max_ntaps = 2 * sos.shape[0] + 1
        min_signal_len = max_ntaps * 3 + 1
        if lead_signal.size < min_signal_len:
            return LeadRejected(
                reason="signal_too_short_for_filter",
                details={
                    "signal_length": int(lead_signal.size),
                    "min_signal_len": int(min_signal_len),
                },
            )
        filtered = sosfiltfilt(sos, lead_signal).astype(np.float32)
        max_gap_samples: int | None = None
        if self.max_gap_ms is not None:
            max_gap_samples = max(1, round(self.max_gap_ms * sampling_rate / 1000.0))
        return LeadPrep(filtered=filtered, max_gap_samples=max_gap_samples)

    def select(self, beat: Beat) -> np.ndarray:
        if beat.filtered_seg is None:
            raise ValueError(
                "turning_points requires a filtered signal; prepare_lead must run first"
            )
        return reduce_turning_points(
            beat.filtered_seg,
            beat.r_peak_local_idx,
            max_gap_samples=beat.max_gap_samples,
        )

    def qc_contract(self, beat: Beat) -> QcContract:
        return QcContract(expected_count=None, anchors=(beat.r_peak_local_idx,))

    def node_amplitude(self, beat: Beat, selected: np.ndarray) -> np.ndarray:
        if self.amplitude_source == "filtered":
            assert beat.filtered_seg is not None
            return beat.filtered_seg[selected].astype(np.float32, copy=False)
        return beat.seg[selected].astype(np.float32, copy=False)


def build_reducer(config: NodeReductionConfig) -> BeatReducer:
    method = config.method
    if method == "none":
        return NoneReducer()
    if method == "uniform":
        assert config.uniform is not None
        return UniformReducer(config.uniform.target_nodes)
    if method == "median_pool":
        assert config.median_pool is not None
        return MedianPoolReducer(config.median_pool.target_nodes)
    if method == "pip_anchored":
        assert config.pip_anchored is not None
        return PipAnchoredReducer(
            config.pip_anchored.target_nodes,
            normalize_distance_axes=config.pip_anchored.normalize_distance_axes,
        )
    if method == "turning_points":
        assert config.turning_points is not None
        return TurningPointsReducer(
            cutoff_hz=config.turning_points.cutoff_hz,
            amplitude_source=config.turning_points.amplitude_source,
            max_gap_ms=config.turning_points.max_gap_ms,
        )
    raise ValueError(f"Unknown reduction method: {method!r}")
