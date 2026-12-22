"""Pydantic models for the LYNX-ECG dataset-build config."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

DEFAULT_POST_R_FRACTION = 0.5
_LEGACY_REDUCTION_KEYS = ("pip_anchored", "uniform", "median_pool", "turning_points")


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class VwPipConfig(_StrictModel):
    target_nodes: int = Field(default=20, ge=7, le=255)
    pip_steps: int = Field(default=3, ge=0)
    metric: Literal["l1", "l2"] = "l2"
    protect_p_t: bool = True
    max_gap_ms: float | None = Field(default=None, gt=0.0)

    @model_validator(mode="after")
    def _validate(self) -> VwPipConfig:
        min_base = 7 if self.protect_p_t else 5
        if self.target_nodes - self.pip_steps < min_base:
            raise ValueError(f"target_nodes - pip_steps must be >= {min_base}")
        return self


class NodeReductionConfig(_StrictModel):
    method: Literal["vw_pip"] = "vw_pip"
    vw_pip: VwPipConfig = Field(default_factory=VwPipConfig)


class SignalFilterConfig(_StrictModel):
    method: Literal["bandpass_butterworth_zero_phase"] = "bandpass_butterworth_zero_phase"
    highpass_hz: float = Field(gt=0.0)
    lowpass_hz: float = Field(gt=0.0)
    order: int = Field(default=4, gt=0)

    @model_validator(mode="after")
    def _validate(self) -> SignalFilterConfig:
        if not (self.highpass_hz < self.lowpass_hz):
            raise ValueError(f"highpass_hz ({self.highpass_hz}) >= lowpass_hz ({self.lowpass_hz})")
        return self


class AmplitudeNormalizationConfig(_StrictModel):
    method: Literal["p95_lead_median"] = "p95_lead_median"


class GraphConfig(_StrictModel):
    type: Literal["natural"] = "natural"
    x_axis: Literal["time_int"] = "time_int"
    storage: Literal["compact_nodes_v2"] = "compact_nodes_v2"
    amplitude_quant_scale: int = Field(default=256, ge=1, le=1024)
    edge_attr_names: list[Literal["delta_t", "delta_y"]] = Field(
        default=["delta_t", "delta_y"], min_length=1
    )


class RPeakDetectionConfig(_StrictModel):
    method: Literal["global_vcg"] = "global_vcg"
    polarity_mode: Literal["auto"] = "auto"
    post_r_fraction: float = Field(default=DEFAULT_POST_R_FRACTION, gt=0.1, lt=0.9)


class QCConfig(_StrictModel):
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
    def _validate(self) -> QCConfig:
        for name in ("rpeak_hr_range_bpm", "beat_rr_range_seconds"):
            lo, hi = getattr(self, name)
            if not (0 < lo < hi):
                raise ValueError(f"{name} must satisfy 0 < lo < hi, got {(lo, hi)}")
        return self


class ReportingConfig(_StrictModel):
    enabled: bool = True
    write_summary_json: bool = True
    write_skipped_jsonl: bool = True
    reports_dir: str = "reports"


class BuildConfig(_StrictModel):
    jobs: int = 16
    chunk_size: int = Field(default=4096, gt=0)
    sort_output: bool = True
    overwrite: bool = False
    compression: Literal["none", "lzf"] = "lzf"

    @model_validator(mode="after")
    def _validate(self) -> BuildConfig:
        if self.jobs == 0 or self.jobs < -1:
            raise ValueError(f"jobs must be -1 or >= 1, got {self.jobs}")
        return self


def normalize_legacy_config_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Strip legacy null/default fields from a stored DatasetConfig dict."""
    out = {k: v for k, v in payload.items() if k != "visualization"}
    if isinstance(nr := out.get("node_reduction"), dict):
        out["node_reduction"] = {
            k: v for k, v in nr.items() if not (k in _LEGACY_REDUCTION_KEYS and v is None)
        }
    if isinstance(gr := out.get("graph"), dict):
        out["graph"] = {
            k: v
            for k, v in gr.items()
            if not (k == "temporal_edges" and v in ([], ()))
            and not (k == "include_edge_type" and v is False)
        }
    return out


class DatasetConfig(_StrictModel):
    dataset_source: Literal["ptbxl", "code15", "codetest", "code100"]
    source_variant: str
    sampling_rate: int | None
    graph_leads: list[int] = Field(min_length=1, max_length=16)
    resample_to_hz: int | None = Field(default=None, gt=0)
    limit_exams: int | None = Field(default=None, gt=0)
    output_path: str | None = None
    ptbxl_label_mapping: Literal["superclass5", "code6_strict"] = "superclass5"
    node_features: list[Literal["amplitude", "t_norm_beat", "dt_consecutive"]] = Field(
        default=["amplitude", "t_norm_beat"], min_length=1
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
    def _strip_legacy(cls, data: Any) -> Any:
        return normalize_legacy_config_payload(data) if isinstance(data, dict) else data

    @property
    def effective_sampling_rate(self) -> int:
        rate = self.resample_to_hz if self.resample_to_hz is not None else self.sampling_rate
        if rate is None:
            raise ValueError("mixed-rate source requires resample_to_hz")
        return rate

    @model_validator(mode="after")
    def _validate(self) -> DatasetConfig:
        from lynx_ecg.data.variants import validate_source_variant

        validate_source_variant(self.dataset_source, self.source_variant, self.sampling_rate)
        sf, fs = self.signal_filter, self.sampling_rate
        if self.ptbxl_label_mapping != "superclass5" and self.dataset_source != "ptbxl":
            raise ValueError("ptbxl_label_mapping requires ptbxl")
        if fs is None and self.resample_to_hz is None:
            raise ValueError("mixed-rate variant requires resample_to_hz")
        if self.resample_to_hz is not None and self.resample_to_hz == fs:
            raise ValueError("resample_to_hz equals sampling_rate")
        if any(i < 0 for i in self.graph_leads) or len(set(self.graph_leads)) != len(
            self.graph_leads
        ):
            raise ValueError("graph_leads must be unique non-negative ints")
        if self.node_features[0] != "amplitude" or len(set(self.node_features)) != len(
            self.node_features
        ):
            raise ValueError("node_features must be unique starting with 'amplitude'")
        if sf is not None and fs is not None and sf.lowpass_hz >= fs / 2.0:
            raise ValueError("signal_filter lowpass_hz >= Nyquist")
        return self


def load_config(path: Path | str) -> DatasetConfig:
    return DatasetConfig.model_validate(json.loads(Path(path).read_text()))
