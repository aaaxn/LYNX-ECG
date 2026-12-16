"""Node-reduction strategies.

Each reduction *method* is a :class:`BeatReducer` that owns everything
method-specific: any lead-level pre-pass (e.g. the turning_points lowpass),
the per-beat selection, the output QC contract, the node-amplitude source, and
the filename token. A new method is one class registered in
:func:`build_reducer`.

The selection algorithms themselves live in :mod:`dataset.reducers`; the
strategies here only wire them to config, the lead pre-pass, and QC.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

from config.models import NodeReductionConfig
from dataset.kernels import BEAT_KEPT, lead_turning_points
from dataset.qc import QcContract
from dataset.reducers import (
    reduce_none,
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

    ``seg`` is the raw beat segment; ``r_peak_local_idx`` is the R-peak
    position within the beat.
    """

    seg: np.ndarray
    r_peak_local_idx: int


class BeatReducer(ABC):
    """A node-reduction method. Stateless across leads; built once per build."""

    @property
    @abstractmethod
    def filename_token(self) -> str:
        """The reducer's token in the dataset filename (e.g. ``k30``, ``kall``)."""

    def prepare_lead(self, lead_signal: np.ndarray, sampling_rate: int) -> LeadPrep | LeadRejected:
        return LeadPrep()

    def prepare_leads(
        self, lead_signals: np.ndarray, sampling_rate: int
    ) -> list[LeadPrep | LeadRejected]:
        return [self.prepare_lead(row, sampling_rate) for row in lead_signals]

    def amplitude_source(self, signal: np.ndarray, prep: LeadPrep) -> np.ndarray:
        return signal

    @abstractmethod
    def select_lead(
        self,
        signal: np.ndarray,
        prep: LeadPrep,
        starts: np.ndarray,
        ends: np.ndarray,
        peaks: np.ndarray,
        status: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, dict[int, str | None]]:
        """Return the selected local indices of every kept beat, their pointers, and failures."""

    @abstractmethod
    def lead_contract(
        self, starts: np.ndarray, ends: np.ndarray, peaks: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return ``expected_count[b]`` (-1 for no exact count) and ``anchors[b, :]``.

        ``anchors`` holds the required local indices of each beat, padded with -1.
        """


class PerBeatReducer(BeatReducer):
    """A reducer that selects the nodes of each beat on its own."""

    @abstractmethod
    def select(self, beat: Beat) -> np.ndarray:
        """Return the selected local node indices ``[int64]`` for one beat."""

    @abstractmethod
    def qc_contract(self, beat: Beat) -> QcContract:
        """The output contract the validator enforces for this beat."""

    def select_lead(
        self,
        signal: np.ndarray,
        prep: LeadPrep,
        starts: np.ndarray,
        ends: np.ndarray,
        peaks: np.ndarray,
        status: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, dict[int, str | None]]:
        parts: list[np.ndarray] = []
        ptr = np.zeros(starts.size + 1, dtype=np.int64)
        failed: dict[int, str | None] = {}
        for b in range(starts.size):
            ptr[b + 1] = ptr[b]
            if status[b] != BEAT_KEPT:
                continue
            start, end = int(starts[b]), int(ends[b])
            beat = Beat(
                seg=signal[start : end + 1],
                r_peak_local_idx=int(peaks[b]) - start,
            )
            try:
                selected = self.select(beat)
            except ValueError as exc:
                failed[b] = repr(exc)
                continue
            if selected.dtype != np.int64:
                failed[b] = None
            parts.append(selected.astype(np.int64, copy=False))
            ptr[b + 1] = ptr[b] + selected.size
        selected_all = np.concatenate(parts) if parts else np.empty(0, dtype=np.int64)
        return selected_all, ptr, failed

    def lead_contract(
        self, starts: np.ndarray, ends: np.ndarray, peaks: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Per-beat :meth:`qc_contract` as arrays."""
        contracts = []
        for start, end, peak in zip(starts.tolist(), ends.tolist(), peaks.tolist(), strict=True):
            beat = Beat(
                seg=np.empty(end - start + 1, dtype=np.float32), r_peak_local_idx=peak - start
            )
            contracts.append(self.qc_contract(beat))
        expected = np.array(
            [-1 if c.expected_count is None else c.expected_count for c in contracts],
            dtype=np.int64,
        )
        return expected, np.full((len(contracts), 0), -1, dtype=np.int64)


class NoneReducer(PerBeatReducer):
    @property
    def filename_token(self) -> str:
        return "kall"

    def select(self, beat: Beat) -> np.ndarray:
        return reduce_none(beat.seg)

    def qc_contract(self, beat: Beat) -> QcContract:
        return QcContract(expected_count=int(beat.seg.shape[0]))


class UniformReducer(PerBeatReducer):
    def __init__(self, target_nodes: int) -> None:
        self.target_nodes = target_nodes

    @property
    def filename_token(self) -> str:
        return f"k{self.target_nodes}"

    def select(self, beat: Beat) -> np.ndarray:
        return reduce_uniform(beat.seg, self.target_nodes)

    def qc_contract(self, beat: Beat) -> QcContract:
        n = int(beat.seg.shape[0])
        return QcContract(expected_count=min(self.target_nodes, n))


class TurningPointsReducer(BeatReducer):
    """Local extrema of a lowpass-filtered signal; variable node count."""

    def __init__(
        self, *, cutoff_hz: float, amplitude_source: str, max_gap_ms: float | None
    ) -> None:
        self.cutoff_hz = cutoff_hz
        self.amplitude_from = amplitude_source
        self.max_gap_ms = max_gap_ms

    @property
    def filename_token(self) -> str:
        token = f"{self.cutoff_hz:g}hz-{self.amplitude_from}"
        if self.max_gap_ms is not None:
            token += f"-mgap{self.max_gap_ms:g}ms"
        return token

    def prepare_lead(self, lead_signal: np.ndarray, sampling_rate: int) -> LeadPrep | LeadRejected:
        return self.prepare_leads(lead_signal.reshape(1, -1), sampling_rate)[0]

    def prepare_leads(
        self, lead_signals: np.ndarray, sampling_rate: int
    ) -> list[LeadPrep | LeadRejected]:
        from dataset.filtering import cached_lowpass_sos, sosfiltfilt_rows

        sos = cached_lowpass_sos(sampling_rate=int(sampling_rate), cutoff_hz=float(self.cutoff_hz))
        max_ntaps = 2 * sos.shape[0] + 1
        min_signal_len = max_ntaps * 3 + 1
        n_samples = lead_signals.shape[1]
        if n_samples < min_signal_len:
            rejected = LeadRejected(
                reason="signal_too_short_for_filter",
                details={"signal_length": int(n_samples), "min_signal_len": int(min_signal_len)},
            )
            return [rejected] * lead_signals.shape[0]
        filtered = sosfiltfilt_rows(sos, lead_signals).astype(np.float32)
        max_gap_samples: int | None = None
        if self.max_gap_ms is not None:
            max_gap_samples = max(1, round(self.max_gap_ms * sampling_rate / 1000.0))
        return [
            LeadPrep(filtered=np.ascontiguousarray(row), max_gap_samples=max_gap_samples)
            for row in filtered
        ]

    def amplitude_source(self, signal: np.ndarray, prep: LeadPrep) -> np.ndarray:
        if self.amplitude_from == "filtered":
            assert prep.filtered is not None
            return prep.filtered
        return signal

    def select_lead(
        self,
        signal: np.ndarray,
        prep: LeadPrep,
        starts: np.ndarray,
        ends: np.ndarray,
        peaks: np.ndarray,
        status: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, dict[int, str | None]]:
        if prep.filtered is None:
            raise ValueError(
                "turning_points requires a filtered signal; prepare_lead must run first"
            )
        max_gap = -1 if prep.max_gap_samples is None else int(prep.max_gap_samples)
        selected, ptr = lead_turning_points(prep.filtered, starts, ends, peaks, status, max_gap)
        return selected, ptr, {}

    def lead_contract(
        self, starts: np.ndarray, ends: np.ndarray, peaks: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        expected = np.full(starts.size, -1, dtype=np.int64)
        return expected, (peaks - starts).astype(np.int64).reshape(-1, 1)


class VwPipReducer(BeatReducer):
    """Indexed-heap Visvalingam-Whyatt (L1/L2) + greedy L-inf PIP refinement."""

    def __init__(
        self,
        *,
        target_nodes: int,
        pip_steps: int,
        metric: str,
        protect_p_t: bool,
        max_gap_ms: float | None,
    ) -> None:
        self.target_nodes = int(target_nodes)
        self.pip_steps = int(pip_steps)
        self.metric = str(metric)
        self.protect_p_t = bool(protect_p_t)
        self.max_gap_ms = max_gap_ms

    @property
    def filename_token(self) -> str:
        token = f"k{self.target_nodes}-p{self.pip_steps}-{self.metric}"
        if not self.protect_p_t:
            token += "-nopt"
        if self.max_gap_ms is not None:
            token += f"-mgap{self.max_gap_ms:g}ms"
        return token

    def select_lead(
        self,
        signal: np.ndarray,
        prep: LeadPrep,
        starts: np.ndarray,
        ends: np.ndarray,
        peaks: np.ndarray,
        status: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, dict[int, str | None]]:
        raise NotImplementedError(
            "vw_pip uses the compact_nodes_v2 exam builder (dataset.vw_pip.lead_vw_pip_select)"
        )

    def lead_contract(
        self, starts: np.ndarray, ends: np.ndarray, peaks: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        expected = np.full(starts.size, -1, dtype=np.int64)
        return expected, (peaks - starts).astype(np.int64).reshape(-1, 1)


def build_reducer(config: NodeReductionConfig) -> BeatReducer:
    method = config.method
    if method == "none":
        return NoneReducer()
    if method == "uniform":
        assert config.uniform is not None
        return UniformReducer(config.uniform.target_nodes)
    if method == "turning_points":
        assert config.turning_points is not None
        return TurningPointsReducer(
            cutoff_hz=config.turning_points.cutoff_hz,
            amplitude_source=config.turning_points.amplitude_source,
            max_gap_ms=config.turning_points.max_gap_ms,
        )
    if method == "vw_pip":
        assert config.vw_pip is not None
        return VwPipReducer(
            target_nodes=config.vw_pip.target_nodes,
            pip_steps=config.vw_pip.pip_steps,
            metric=config.vw_pip.metric,
            protect_p_t=config.vw_pip.protect_p_t,
            max_gap_ms=config.vw_pip.max_gap_ms,
        )
    raise ValueError(f"Unknown reduction method: {method!r}")
