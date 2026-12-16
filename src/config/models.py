"""Pydantic models for the LYNX v3 (compact_nodes_v2) dataset-build config."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from config.vocabulary import RPeakPolarityMode

DEFAULT_POST_R_FRACTION = 0.5


def _default_edge_attr_names() -> list[Literal["delta_t", "delta_y"]]:
    return ["delta_t", "delta_y"]


def _default_node_features() -> list[Literal["amplitude", "t_norm_beat", "dt_consecutive"]]:
    return ["amplitude", "t_norm_beat"]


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

    method: Literal["vw_pip"] = "vw_pip"
    vw_pip: VwPipConfig = Field(default_factory=VwPipConfig)

    @model_validator(mode="before")
    @classmethod
    def _strip_legacy_nulls(cls, data: Any) -> Any:
        if isinstance(data, dict):
            data = dict(data)
            for key in ("pip_anchored", "uniform", "median_pool", "turning_points"):
                if key in data and data[key] is None:
                    data.pop(key)
        return data


class SignalFilterConfig(BaseModel):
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
    model_config = ConfigDict(extra="forbid")
    method: Literal["p95_lead_median"] = "p95_lead_median"


class GraphConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["natural"] = "natural"
    x_axis: Literal["time_int"] = "time_int"
    storage: Literal["compact_nodes_v2"] = "compact_nodes_v2"
    amplitude_quant_scale: int = Field(default=256, ge=1, le=1024)
    edge_attr_names: list[Literal["delta_t", "delta_y"]] = Field(
        default_factory=_default_edge_attr_names
    )

    @model_validator(mode="before")
    @classmethod
    def _strip_legacy_defaults(cls, data: Any) -> Any:
        if isinstance(data, dict):
            data = dict(data)
            if data.get("temporal_edges") == []:
                data.pop("temporal_edges")
            if data.get("include_edge_type") is False:
                data.pop("include_edge_type")
        return data

    @model_validator(mode="after")
    def _validate_graph(self) -> GraphConfig:
        if not self.edge_attr_names:
            raise ValueError("compact_nodes_v2 storage requires non-empty graph.edge_attr_names")
        return self


class RPeakDetectionConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    method: Literal["global_vcg"] = "global_vcg"
    polarity_mode: RPeakPolarityMode = "auto"
    post_r_fraction: float = Field(default=DEFAULT_POST_R_FRACTION, gt=0.1, lt=0.9)

    @model_validator(mode="after")
    def _validate_rpeaks(self) -> RPeakDetectionConfig:
        if self.polarity_mode != "auto":
            raise ValueError(
                "rpeak_detection.method='global_vcg' only supports polarity_mode='auto'"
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
    node_reduction: NodeReductionConfig = Field(default_factory=NodeReductionConfig)
    graph: GraphConfig = Field(default_factory=GraphConfig)
    rpeak_detection: RPeakDetectionConfig = Field(default_factory=RPeakDetectionConfig)
    qc: QCConfig = Field(default_factory=QCConfig)
    reporting: ReportingConfig = Field(default_factory=ReportingConfig)
    build: BuildConfig = Field(default_factory=BuildConfig)

    @model_validator(mode="before")
    @classmethod
    def _strip_legacy_visualization(cls, data: Any) -> Any:
        if isinstance(data, dict) and "visualization" in data:
            data = dict(data)
            data.pop("visualization")
        return data

    @property
    def effective_sampling_rate(self) -> int:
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
                f"resample_to_hz={self.resample_to_hz} equals the source sampling_rate; omit it"
            )
        if not self.graph_leads:
            raise ValueError("graph_leads cannot be empty")
        if any(lead < 0 for lead in self.graph_leads):
            raise ValueError(f"graph_leads must be non-negative, got {self.graph_leads}")
        if len(set(self.graph_leads)) != len(self.graph_leads):
            raise ValueError(f"graph_leads must be unique, got {self.graph_leads}")
        if len(self.graph_leads) > 16:
            raise ValueError(
                f"compact_nodes_v2 exam_lead_mask (uint16) supports at most 16 leads, "
                f"got {len(self.graph_leads)}"
            )
        if self.limit_exams is not None and self.limit_exams <= 0:
            raise ValueError(f"limit_exams must be positive when set, got {self.limit_exams}")
        if not self.node_features or self.node_features[0] != "amplitude":
            raise ValueError("node_features[0] must be 'amplitude'")
        if len(set(self.node_features)) != len(self.node_features):
            raise ValueError(f"node_features must be unique, got {self.node_features}")
        if self.signal_filter is not None and self.sampling_rate is not None:
            nyquist = self.sampling_rate / 2.0
            if self.signal_filter.lowpass_hz >= nyquist:
                raise ValueError(
                    f"signal_filter lowpass_hz={self.signal_filter.lowpass_hz} must be "
                    f"below Nyquist frequency ({nyquist} Hz for source sampling rate "
                    f"{self.sampling_rate})"
                )
        return self


def canonical_config_dict(config: DatasetConfig) -> dict[str, Any]:
    return json.loads(config.model_dump_json())


def canonical_config_json(config: DatasetConfig) -> str:
    return config.model_dump_json()


def normalize_legacy_config_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Strip legacy v1/v2 null/default fields from an HDF5 ``config_json`` dict."""
    out = dict(payload)
    out.pop("visualization", None)
    if isinstance(out.get("node_reduction"), dict):
        nr = dict(out["node_reduction"])
        for key in ("pip_anchored", "uniform", "median_pool", "turning_points"):
            if key in nr and nr[key] is None:
                nr.pop(key)
        out["node_reduction"] = nr
    if isinstance(out.get("graph"), dict):
        gr = dict(out["graph"])
        if gr.get("temporal_edges") == []:
            gr.pop("temporal_edges")
        if gr.get("include_edge_type") is False:
            gr.pop("include_edge_type")
        out["graph"] = gr
    return out


def load_config(path: Path | str) -> DatasetConfig:
    with Path(path).open("r") as f:
        return DatasetConfig.model_validate(json.load(f))
