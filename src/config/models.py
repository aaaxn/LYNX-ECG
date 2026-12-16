"""Pydantic models for the current dataset-build configuration contract."""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SerializerFunctionWrapHandler,
    model_serializer,
    model_validator,
)

from config.vocabulary import RPeakPolarityMode


def _default_edge_attr_names() -> list[Literal["delta_t", "delta_y"]]:
    return ["delta_t", "delta_y"]


def _default_node_features() -> list[Literal["amplitude", "t_norm_beat", "dt_consecutive"]]:
    return ["amplitude", "t_norm_beat"]


class UniformConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    target_nodes: int = Field(gt=0)


class TurningPointsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    cutoff_hz: float = Field(default=40.0, gt=0.0)
    amplitude_source: Literal["original", "filtered"] = "original"
    max_gap_ms: float | None = Field(default=None, gt=0.0)


class VwPipConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    target_nodes: int = Field(default=20, ge=7, le=255)
    pip_steps: int = Field(default=3, ge=0)
    metric: Literal["l1", "l2"] = "l2"
    protect_p_t: bool = True
    max_gap_ms: float | None = Field(default=None, gt=0.0)

    @model_validator(mode="after")
    def _validate(self) -> VwPipConfig:
        min_base = 7 if self.protect_p_t else 5
        if self.target_nodes - self.pip_steps < min_base:
            raise ValueError(
                f"vw_pip requires target_nodes - pip_steps >= {min_base}, got "
                f"target_nodes={self.target_nodes}, pip_steps={self.pip_steps}"
            )
        return self


class NodeReductionConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    method: Literal["none", "uniform", "turning_points", "vw_pip"]

    pip_anchored: None = None
    uniform: UniformConfig | None = None
    median_pool: None = None
    turning_points: TurningPointsConfig | None = None
    vw_pip: VwPipConfig | None = None

    @model_serializer(mode="wrap")
    def _serialize(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        data = dict(handler(self))
        if self.vw_pip is None:
            data.pop("vw_pip", None)
        return data

    @model_validator(mode="after")
    def _validate_method_subconfig(self) -> NodeReductionConfig:
        method_to_field = {
            "uniform": "uniform",
            "turning_points": "turning_points",
            "vw_pip": "vw_pip",
        }

        if self.method == "none":
            for field_name in method_to_field.values():
                if getattr(self, field_name) is not None:
                    warnings.warn(
                        f"{field_name} sub-config is ignored when method='none'",
                        stacklevel=2,
                    )
            return self

        expected_field = method_to_field.get(self.method)
        if expected_field is None:
            return self

        if getattr(self, expected_field) is None:
            raise ValueError(f"method={self.method!r} requires a '{expected_field}' sub-config")

        for field_name in method_to_field.values():
            if field_name != expected_field and getattr(self, field_name) is not None:
                raise ValueError(
                    f"method={self.method!r} does not accept '{field_name}' sub-config"
                )

        return self


class SignalFilterConfig(BaseModel):
    """Source-level pre-filter applied to each lead at its native rate, before
    R-peak detection, resampling, and graph construction.

    Set it when building a *raw* source (e.g. code100 WFDB) that must match the
    filtered amplitude domain of code15/codetest. Leave unset (``None``) for
    sources whose signal is already filtered upstream.
    """

    model_config = ConfigDict(extra="forbid")

    method: Literal["bandpass_butterworth_zero_phase"] = "bandpass_butterworth_zero_phase"
    highpass_hz: float = Field(gt=0.0)
    lowpass_hz: float = Field(gt=0.0)
    order: int = Field(default=4, gt=0)

    @model_validator(mode="after")
    def _validate(self) -> SignalFilterConfig:
        if not (self.highpass_hz < self.lowpass_hz):
            raise ValueError(
                "signal_filter requires highpass_hz < lowpass_hz, got "
                f"highpass_hz={self.highpass_hz} >= lowpass_hz={self.lowpass_hz}"
            )
        return self


class AmplitudeNormalizationConfig(BaseModel):
    """Per-exam amplitude rescaling applied as a source transform, after the
    optional band-pass and resample and before R-peak detection and graph
    construction.

    Divides every lead of an exam by a single per-exam scale so the node
    amplitude feature lives in a gain-invariant canonical scale, independent of
    the storage units / recording gain of the source. Because one scalar is
    applied to all leads, inter-lead amplitude ratios are preserved (and the
    visibility-graph topology, which is invariant to a positive uniform scale,
    is unchanged, only the stored amplitude feature value differs).

    ``p95_lead_median``: the scale is the median across ``graph_leads`` of each
    lead's 95th-percentile absolute amplitude. The inner p95 is robust to
    isolated spikes within a lead; the outer median is robust to a single
    dead/noisy lead. Leads whose index is out of the signal's bounds are
    excluded from the statistic (they are reported per-lead downstream).

    Leave unset (``None``) to store raw source amplitudes. Enabling it changes
    the meaning of ``qc.beat_min_amplitude`` from an absolute physical threshold
    to one relative to the exam's canonical scale.
    """

    model_config = ConfigDict(extra="forbid")

    method: Literal["p95_lead_median"] = "p95_lead_median"


class GraphConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["natural"] = "natural"
    x_axis: Literal["index", "time_int"] = "index"
    storage: Literal["stored_v1", "compact_nodes_v2"] = "stored_v1"
    amplitude_quant_scale: int | None = Field(default=None, ge=1, le=1024)
    temporal_edges: list[int] = Field(default_factory=list)
    include_edge_type: bool = False
    edge_attr_names: list[Literal["delta_t", "delta_y"]] = Field(
        default_factory=_default_edge_attr_names
    )

    @model_serializer(mode="wrap")
    def _serialize(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        data = dict(handler(self))
        if self.storage == "stored_v1":
            data.pop("storage", None)
            data.pop("amplitude_quant_scale", None)
        return data

    @model_validator(mode="after")
    def _validate_graph(self) -> GraphConfig:
        if self.temporal_edges:
            raise ValueError(
                "temporal_edges must be []; non-empty temporal edges are not implemented"
            )
        if self.include_edge_type:
            raise ValueError(
                "include_edge_type must be False; edge_type is only meaningful "
                "with temporal_edges != [], which is not supported"
            )
        if self.storage == "compact_nodes_v2":
            if self.x_axis != "time_int":
                raise ValueError("compact_nodes_v2 storage requires graph.x_axis='time_int'")
            if self.amplitude_quant_scale is None:
                raise ValueError(
                    "compact_nodes_v2 storage requires a positive graph.amplitude_quant_scale"
                )
            if not self.edge_attr_names:
                raise ValueError(
                    "compact_nodes_v2 storage requires non-empty graph.edge_attr_names"
                )
        else:
            if self.x_axis != "index":
                raise ValueError("stored_v1 storage requires graph.x_axis='index'")
            if self.amplitude_quant_scale is not None:
                raise ValueError(
                    "graph.amplitude_quant_scale is only valid with storage='compact_nodes_v2'"
                )
        return self


DEFAULT_POST_R_FRACTION = 0.55


class RPeakDetectionConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    method: Literal["neurokit", "global_vcg"] = "neurokit"
    polarity_mode: RPeakPolarityMode = "auto"
    post_r_fraction: float | None = Field(default=None, gt=0.1, lt=0.9)

    @model_serializer(mode="wrap")
    def _serialize(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        data = dict(handler(self))
        if self.method == "neurokit":
            data.pop("post_r_fraction", None)
        return data

    @model_validator(mode="after")
    def _validate_rpeaks(self) -> RPeakDetectionConfig:
        if self.method == "global_vcg":
            if self.polarity_mode != "auto":
                raise ValueError(
                    "rpeak_detection.method='global_vcg' only supports polarity_mode='auto'"
                )
            if self.post_r_fraction is None:
                self.post_r_fraction = DEFAULT_POST_R_FRACTION
        elif self.post_r_fraction is not None:
            raise ValueError(
                "post_r_fraction is only valid with rpeak_detection.method='global_vcg'"
            )
        return self


class QCConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    partial_beats: Literal["keep_with_flags"] = "keep_with_flags"
    min_valid_beats_per_lead: int = Field(default=3, ge=1)
    min_valid_leads_per_exam: int = Field(default=1, ge=1)
    rpeak_min_count: int = Field(default=3, ge=3)
    rpeak_hr_range_bpm: tuple[float, float] = (30.0, 240.0)
    beat_rr_range_seconds: tuple[float, float] = (0.25, 4.0)
    beat_min_amplitude: float = Field(default=1e-4, gt=0)
    min_samples_per_beat: int = Field(default=3, ge=2)
    skip_duration_check_for_boundary_beats: bool = True

    @model_validator(mode="after")
    def _validate_ranges(self) -> QCConfig:
        lo, hi = self.rpeak_hr_range_bpm
        if not (lo > 0 and hi > lo):
            raise ValueError(
                f"rpeak_hr_range_bpm must satisfy 0 < lo < hi, got {self.rpeak_hr_range_bpm}"
            )
        lo, hi = self.beat_rr_range_seconds
        if not (lo > 0 and hi > lo):
            raise ValueError(
                f"beat_rr_range_seconds must satisfy 0 < lo < hi, got {self.beat_rr_range_seconds}"
            )
        return self


class ReportingConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    write_summary_json: bool = True
    write_skipped_jsonl: bool = True
    reports_dir: str = "reports"


class VisualizationConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    smoke_during_build: bool = True
    format: Literal["png", "pdf"] = "png"
    dpi: int = Field(default=120, gt=0)
    seed: int = 42


class BuildConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    jobs: int = 16
    chunk_size: int = Field(default=4096, gt=0)
    sort_output: bool = True
    overwrite: bool = False
    compression: Literal["none", "lzf"] = "lzf"

    @model_validator(mode="after")
    def _validate_jobs(self) -> BuildConfig:
        if self.jobs == 0 or self.jobs < -1:
            raise ValueError(f"jobs must be -1 or >= 1, got {self.jobs}")
        return self


class DatasetConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dataset_source: Literal["ptbxl", "code15", "codetest", "code100"]
    source_variant: str
    sampling_rate: int | None
    graph_leads: list[int]

    resample_to_hz: int | None = Field(default=None, gt=0)

    limit_exams: int | None = None
    output_path: str | None = None

    ptbxl_label_mapping: Literal["superclass5", "code6_strict"] = "superclass5"

    node_features: list[Literal["amplitude", "t_norm_beat", "dt_consecutive"]] = Field(
        default_factory=_default_node_features
    )

    signal_filter: SignalFilterConfig | None = None

    amplitude_normalization: AmplitudeNormalizationConfig | None = None

    node_reduction: NodeReductionConfig
    graph: GraphConfig = Field(default_factory=GraphConfig)
    rpeak_detection: RPeakDetectionConfig = Field(default_factory=RPeakDetectionConfig)
    qc: QCConfig = Field(default_factory=QCConfig)
    reporting: ReportingConfig = Field(default_factory=ReportingConfig)
    visualization: VisualizationConfig = Field(default_factory=VisualizationConfig)
    build: BuildConfig = Field(default_factory=BuildConfig)

    @property
    def is_compact_v2(self) -> bool:
        return self.graph.storage == "compact_nodes_v2"

    @property
    def effective_sampling_rate(self) -> int:
        """The rate the built graphs live at: ``resample_to_hz`` if set, else the source rate."""
        rate = self.resample_to_hz if self.resample_to_hz is not None else self.sampling_rate
        if rate is None:
            raise ValueError("a mixed-rate source has no graph rate without resample_to_hz")
        return rate

    @model_validator(mode="after")
    def _validate_top_level(self) -> DatasetConfig:
        from dataset.sources import validate_source_variant

        validate_source_variant(self.dataset_source, self.source_variant, self.sampling_rate)

        if self.ptbxl_label_mapping != "superclass5" and self.dataset_source != "ptbxl":
            raise ValueError(
                f"ptbxl_label_mapping={self.ptbxl_label_mapping!r} is only valid for "
                f"dataset_source='ptbxl', got dataset_source={self.dataset_source!r}"
            )

        if self.sampling_rate is None and self.resample_to_hz is None:
            raise ValueError(
                f"source_variant={self.source_variant!r} is mixed-rate; set resample_to_hz "
                "so that every exam's graphs share one sampling rate"
            )
        if self.resample_to_hz is not None and self.resample_to_hz == self.sampling_rate:
            raise ValueError(
                f"resample_to_hz={self.resample_to_hz} equals the source sampling_rate; "
                "omit it (a no-op resample is a config mistake)"
            )

        if not self.graph_leads:
            raise ValueError("graph_leads cannot be empty")
        if any(lead < 0 for lead in self.graph_leads):
            raise ValueError(f"graph_leads must be non-negative, got {self.graph_leads}")
        if len(set(self.graph_leads)) != len(self.graph_leads):
            raise ValueError(f"graph_leads must be unique, got {self.graph_leads}")

        if self.limit_exams is not None and self.limit_exams <= 0:
            raise ValueError(f"limit_exams must be positive when set, got {self.limit_exams}")

        if "amplitude" not in self.node_features:
            raise ValueError(
                "node_features must contain 'amplitude' (column 0 is required for "
                "the delta_y edge attribute formula)"
            )
        if self.node_features[0] != "amplitude":
            raise ValueError("node_features[0] must be 'amplitude' (delta_y reads column 0)")
        if len(set(self.node_features)) != len(self.node_features):
            raise ValueError(f"node_features must be unique, got {self.node_features}")

        if (
            self.node_reduction.method == "turning_points"
            and self.node_reduction.turning_points is not None
        ):
            nyquist = self.effective_sampling_rate / 2.0
            cutoff = self.node_reduction.turning_points.cutoff_hz
            if cutoff >= nyquist:
                raise ValueError(
                    f"turning_points cutoff_hz={cutoff} must be below Nyquist "
                    f"frequency ({nyquist} Hz for effective sampling rate "
                    f"{self.effective_sampling_rate})"
                )

        if self.signal_filter is not None and self.sampling_rate is not None:
            nyquist = self.sampling_rate / 2.0
            if self.signal_filter.lowpass_hz >= nyquist:
                raise ValueError(
                    f"signal_filter lowpass_hz={self.signal_filter.lowpass_hz} must be "
                    f"below Nyquist frequency ({nyquist} Hz for source sampling rate "
                    f"{self.sampling_rate})"
                )

        if self.is_compact_v2:
            if self.rpeak_detection.method != "global_vcg":
                raise ValueError(
                    "compact_nodes_v2 storage requires rpeak_detection.method='global_vcg'"
                )
            if self.node_reduction.method != "vw_pip":
                raise ValueError("compact_nodes_v2 storage requires node_reduction.method='vw_pip'")
            if len(self.graph_leads) > 16:
                raise ValueError(
                    f"compact_nodes_v2 exam_lead_mask (uint16) supports at most 16 leads, "
                    f"got {len(self.graph_leads)}"
                )
        else:
            if self.rpeak_detection.method != "neurokit":
                raise ValueError(
                    "rpeak_detection.method='global_vcg' requires graph.storage='compact_nodes_v2'"
                )
            if self.node_reduction.method == "vw_pip":
                raise ValueError(
                    "node_reduction.method='vw_pip' requires graph.storage='compact_nodes_v2'"
                )

        return self


def canonical_config_dict(config: DatasetConfig) -> dict[str, Any]:
    """Return the canonical JSON-serializable dict for ``config``."""
    return json.loads(config.model_dump_json())


def canonical_config_json(config: DatasetConfig) -> str:
    """Return the canonical compact JSON string written to HDF5 ``config_json``."""
    return config.model_dump_json()


def load_config(path: Path | str) -> DatasetConfig:
    p = Path(path)
    with p.open("r") as f:
        data = json.load(f)
    return DatasetConfig.model_validate(data)
