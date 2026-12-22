"""The JSON training preset. Unknown keys are errors."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, get_args

from pydantic import BaseModel, ConfigDict, Field, model_validator

if TYPE_CHECKING:
    from lynx_ecg.model.lynx import LynxECGModel

SplitName = Literal["split_paper", "split_patient_free", "split_normal"]
FileSplitName = Literal["split_paper", "split_patient_free"]
BeatEncoderType = Literal["graph_attention", "graph", "attention", "pointwise"]
RhythmSource = Literal["handcrafted", "learned"]


class _Config(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class BeatEncoderConfig(_Config):
    """The beat encoder: message passing, self-attention, both in parallel, or neither."""

    type: BeatEncoderType = "graph_attention"
    layers: int = Field(default=3, gt=0)
    mlp_hidden: int = Field(default=256, gt=0)
    heads: int = Field(default=4, gt=0)
    attn_dropout: float | None = Field(default=None, ge=0.0, lt=1.0)
    layerscale_init: float = Field(default=0.1, gt=0.0, allow_inf_nan=False)
    ffn_mult: float = Field(default=2.0, gt=0.0, allow_inf_nan=False)


class ModelConfig(_Config):
    hidden_channels: int = Field(default=128, gt=0)
    in_channels: int = Field(default=2, gt=0)
    edge_dim: int = Field(default=2, gt=0)
    beat_encoder: BeatEncoderConfig = Field(default_factory=BeatEncoderConfig)
    rhythm: RhythmSource = "handcrafted"
    dropout: float = Field(default=0.08, ge=0.0, le=1.0)
    head_hidden_multiplier: float = Field(default=0.5, gt=0.0)
    head_dropout: float = Field(default=0.12, ge=0.0, le=1.0)
    axial_layers: int = Field(default=2, gt=0)
    axial_lead_layers: int = Field(default=1, ge=0)
    axial_heads: int = Field(default=4, gt=0)
    axial_dropout: float | None = Field(default=None, ge=0.0, lt=1.0)

    @model_validator(mode="after")
    def _heads_divide_hidden(self) -> ModelConfig:
        width, beat_heads = self.hidden_channels, self.beat_encoder.heads
        if width % self.axial_heads or width % beat_heads:
            raise ValueError(
                f"hidden_channels ({width}) must be divisible by axial_heads "
                f"({self.axial_heads}) and beat_encoder.heads ({beat_heads})"
            )
        if width // beat_heads % 2:
            raise ValueError(f"beat encoder head size ({width // beat_heads}) must be even")
        return self

    def build(self, *, num_classes: int, num_leads: int) -> LynxECGModel:
        from lynx_ecg.model.lynx import LynxECGModel

        options = self.model_dump(exclude={"beat_encoder"}, exclude_none=True)
        beat = self.beat_encoder.model_dump(exclude_none=True)
        options |= {f"beat_encoder_{name}": value for name, value in beat.items()}
        return LynxECGModel(num_classes=num_classes, num_leads=num_leads, **options)


class OptimConfig(_Config):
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
    grad_clip_norm: float | None = Field(default=1.0, gt=0.0, allow_inf_nan=False)
    compile: bool = False
    log_every_steps: int = Field(default=50, gt=0)
    num_workers: int = Field(default=2, ge=0)
    shuffle_block_exams: int | None = Field(default=65536, gt=0)
    seed: int = Field(default=0, ge=0)
    schedule: Literal["plateau", "cosine"] = "cosine"
    warmup_epochs: float = Field(default=0.0, ge=0.0)
    ema_decay: float | None = Field(default=None, gt=0.0, lt=1.0)

    @model_validator(mode="after")
    def _warmup_needs_cosine(self) -> OptimConfig:
        if self.warmup_epochs > 0 and self.schedule != "cosine":
            raise ValueError("warmup_epochs needs schedule='cosine'")
        return self


class DDPConfig(_Config):
    launcher: Literal["single", "ddp"] = "single"
    gpus: int = Field(default=1, gt=0)


class SubgraphRepresentationConfig(_Config):
    """The edges that the loader builds for each beat, and their attributes."""

    adjacency: Literal["dual_visibility", "upper_visibility", "temporal_chain"] = "dual_visibility"
    edge_attributes: Literal["derived", "zero"] = "derived"


class AugmentConfig(_Config):
    """Random changes to training exams. Validation and test exams never change."""

    lead_dropout_p: float = Field(default=0.0, ge=0.0, le=1.0)
    lead_dropout_max: int = Field(default=2, gt=0)
    amplitude_scale: tuple[float, float] | None = None
    amplitude_noise_std: float = Field(default=0.0, ge=0.0)

    @model_validator(mode="after")
    def _scale_range(self) -> AugmentConfig:
        if self.amplitude_scale and not 0 < self.amplitude_scale[0] <= self.amplitude_scale[1]:
            raise ValueError(f"amplitude_scale needs 0 < low <= high, got {self.amplitude_scale}")
        return self


class SamplingConfig(_Config):
    """The training exams of one epoch: all of them, or all positives and ``n_neg`` negatives."""

    mode: Literal["natural", "dynamic_pos_neg"] = "natural"
    n_neg: int | None = Field(default=None, gt=0)
    cyclic_ipw: bool = Field(default=False, exclude_if=lambda value: not value)

    @model_validator(mode="after")
    def _options_match_mode(self) -> SamplingConfig:
        if self.mode == "dynamic_pos_neg" and self.n_neg is None:
            raise ValueError("mode='dynamic_pos_neg' needs n_neg, the negatives per epoch")
        if self.mode == "natural" and (self.cyclic_ipw or self.n_neg is not None):
            raise ValueError("n_neg and cyclic_ipw need mode='dynamic_pos_neg'")
        return self


class TrainPreset(_Config):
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


def load_train_preset(path: Path | str, overrides: dict[str, Any] | None = None) -> TrainPreset:
    """Read a preset. ``overrides`` maps a key such as ``"optim.seed"`` to its new value."""
    values = json.loads(Path(path).read_text())
    for name, value in (overrides or {}).items():
        *section, key = name.split(".")
        target = values
        for part in section:
            target[part] = target.get(part) or {}
            target = target[part]
        target[key] = value
    return TrainPreset.model_validate(values)
