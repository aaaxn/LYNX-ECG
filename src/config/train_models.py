"""Pydantic v2 models for the LYNX v3 training-stack JSON config (``extra='forbid'``)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, get_args

from pydantic import BaseModel, ConfigDict, Field, model_validator

from config.vocabulary import FileSplitName, SplitName

if TYPE_CHECKING:
    from models.hier_model import LynxECGModel


class BeatEncoderConfig(BaseModel):
    """Knobs for the ``BeatGraphGPS`` Phase 1 beat encoder."""

    model_config = ConfigDict(extra="forbid")

    layers: int = Field(default=3, gt=0)
    mlp_hidden: int = Field(default=256, gt=0)
    heads: int = Field(default=4, gt=0)
    attn_dropout: float | None = Field(default=None, ge=0.0, lt=1.0)
    layerscale_init: float = Field(default=0.1, gt=0.0, allow_inf_nan=False)
    ffn_mult: float = Field(default=2.0, gt=0.0, allow_inf_nan=False)


class ModelConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    hidden_channels: int = Field(default=128, gt=0)
    in_channels: int = Field(default=2, gt=0)
    edge_dim: int = Field(default=2, gt=0)
    beat_encoder: BeatEncoderConfig = Field(default_factory=BeatEncoderConfig)
    dropout: float = Field(default=0.08, ge=0.0, le=1.0)
    head_hidden_multiplier: float = Field(default=0.5, gt=0.0)
    head_dropout: float = Field(default=0.12, ge=0.0, le=1.0)
    axial_layers: int = Field(default=2, gt=0)
    axial_lead_layers: int = Field(default=1, ge=0)
    axial_heads: int = Field(default=4, gt=0)
    axial_dropout: float | None = Field(default=None, ge=0.0, lt=1.0)

    @model_validator(mode="after")
    def _heads_divide_hidden(self) -> ModelConfig:
        if self.hidden_channels % self.axial_heads != 0:
            raise ValueError(
                f"hidden_channels ({self.hidden_channels}) must be divisible by "
                f"axial_heads ({self.axial_heads})"
            )
        beat_heads = self.beat_encoder.heads
        if self.hidden_channels % beat_heads != 0:
            raise ValueError(
                f"hidden_channels ({self.hidden_channels}) must be divisible by "
                f"beat_encoder.heads ({beat_heads})"
            )
        if (self.hidden_channels // beat_heads) % 2 != 0:
            raise ValueError(
                f"beat_encoder head_dim ({self.hidden_channels // beat_heads}) "
                "must be even for Continuous-Time RoPE"
            )
        return self

    def build(self, *, num_classes: int, num_leads: int) -> LynxECGModel:
        """Instantiate the :class:`LynxECGModel` this config describes."""
        from models.hier_model import LynxECGModel

        beat = self.beat_encoder
        beat_kwargs: dict[str, Any] = {
            "beat_encoder_layers": beat.layers,
            "beat_encoder_mlp_hidden": beat.mlp_hidden,
            "beat_encoder_heads": beat.heads,
            "beat_encoder_layerscale_init": beat.layerscale_init,
            "beat_encoder_ffn_mult": beat.ffn_mult,
        }
        if beat.attn_dropout is not None:
            beat_kwargs["beat_encoder_attn_dropout"] = beat.attn_dropout

        return LynxECGModel(
            num_classes=num_classes,
            num_leads=num_leads,
            **beat_kwargs,
            **self.model_dump(exclude={"beat_encoder"}),
        )


class OptimConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    epochs: int = Field(default=14, gt=0)
    batch_size: int = Field(default=64, gt=0)
    eval_batch_size: int | None = Field(default=None, gt=0)
    gradient_accumulation_steps: int = Field(default=1, gt=0)
    lr: float = Field(default=1.9e-3, gt=0.0)
    weight_decay: float = Field(default=0.01, ge=0.0)
    early_stop_patience: int = Field(default=16, gt=0)
    scheduler_patience: int = Field(default=2, ge=0)
    scheduler_factor: float = Field(default=0.5, gt=0.0, lt=1.0)
    eval_val_every_epochs: int = Field(default=1, gt=0)
    grad_clip_norm: float | None = Field(default=1.0)
    compile: bool = Field(default=False)
    log_every_steps: int = Field(default=50, gt=0)
    num_workers: int = Field(default=2, ge=0)
    shuffle_block_exams: int | None = Field(default=65536, gt=0)
    seed: int = 0
    schedule: Literal["plateau", "cosine"] = Field(default="cosine")
    warmup_epochs: float = Field(default=0.0, ge=0.0)
    ema_decay: float | None = Field(default=None, gt=0.0, lt=1.0)

    @model_validator(mode="after")
    def _validate_optim(self) -> OptimConfig:
        if self.grad_clip_norm is not None and (
            not math.isfinite(self.grad_clip_norm) or self.grad_clip_norm <= 0
        ):
            raise ValueError(
                f"grad_clip_norm must be > 0 and finite, or None (off), got {self.grad_clip_norm}"
            )
        if self.warmup_epochs > 0 and self.schedule != "cosine":
            raise ValueError("warmup_epochs needs schedule='cosine'")
        return self


class DDPConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    launcher: Literal["single", "ddp"] = "single"
    gpus: int = Field(default=1, gt=0)


class SubgraphRepresentationConfig(BaseModel):
    """Load-time beat-graph topology and edge-feature policy."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    adjacency: Literal["dual_visibility", "upper_visibility", "temporal_chain"] = "dual_visibility"
    edge_attributes: Literal["derived", "zero"] = "derived"

    @model_validator(mode="before")
    @classmethod
    def _map_legacy_adjacency(cls, data: Any) -> Any:
        if isinstance(data, dict) and data.get("adjacency") == "stored_visibility":
            return {**data, "adjacency": "upper_visibility"}
        return data


class AugmentConfig(BaseModel):
    """Load-time augmentation of train exams. Validation and test exams are never augmented."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    lead_dropout_p: float = Field(default=0.0, ge=0.0, le=1.0)
    lead_dropout_max: int = Field(default=2, gt=0)
    amplitude_scale: tuple[float, float] | None = None
    amplitude_noise_std: float = Field(default=0.0, ge=0.0)

    @model_validator(mode="after")
    def _scale_range(self) -> AugmentConfig:
        if self.amplitude_scale is not None:
            lo, hi = self.amplitude_scale
            if not 0.0 < lo <= hi:
                raise ValueError(f"amplitude_scale must satisfy 0 < lo <= hi, got {lo}, {hi}")
        return self


class SamplingConfig(BaseModel):
    """How each training epoch draws exams from the train split."""

    model_config = ConfigDict(extra="forbid")

    mode: Literal["natural", "dynamic_pos_neg"] = "natural"
    n_neg: int | None = Field(default=None, gt=0)
    cyclic_ipw: bool = Field(default=False, exclude_if=lambda value: not value)

    @model_validator(mode="after")
    def _n_neg_matches_mode(self) -> SamplingConfig:
        if self.mode == "dynamic_pos_neg" and self.n_neg is None:
            raise ValueError("mode='dynamic_pos_neg' requires n_neg (negatives per epoch)")
        if self.mode == "natural" and self.cyclic_ipw:
            raise ValueError("cyclic_ipw requires mode='dynamic_pos_neg'")
        if self.mode == "natural" and self.n_neg is not None:
            raise ValueError("mode='natural' does not accept n_neg")
        return self


class TrainPreset(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_name: str
    dataset_path: str
    test_dataset_path: str | None
    split: SplitName
    split_paths: dict[FileSplitName, str] = Field(default_factory=dict)
    results_dir: str = "results"
    subgraph_representation: SubgraphRepresentationConfig = Field(
        default_factory=SubgraphRepresentationConfig
    )

    model: ModelConfig = Field(default_factory=ModelConfig)
    optim: OptimConfig = Field(default_factory=OptimConfig)
    ddp: DDPConfig = Field(default_factory=DDPConfig)
    sampling: SamplingConfig = Field(default_factory=SamplingConfig)
    augment: AugmentConfig | None = None

    @model_validator(mode="after")
    def _file_split_has_path(self) -> TrainPreset:
        if self.split in get_args(FileSplitName) and self.split not in self.split_paths:
            raise ValueError(f"split={self.split!r} needs a CSV in split_paths[{self.split!r}]")
        return self


def load_train_preset(path: Path | str) -> TrainPreset:
    """Load and validate a JSON training preset."""
    with Path(path).open("r") as f:
        return TrainPreset.model_validate(json.load(f))
