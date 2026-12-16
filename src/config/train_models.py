"""Pydantic v2 model for the training-stack JSON config (``extra='forbid'``)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, get_args

from pydantic import BaseModel, ConfigDict, Field, model_validator

from config.vocabulary import BeatEncoder, FileSplitName, SplitName

if TYPE_CHECKING:
    from models.hier_model import LynxECGModel


class MlpBeatEncoderConfig(BaseModel):
    """Knobs read by ``beat_encoder.method='gine'``."""

    model_config = ConfigDict(extra="forbid")

    mlp_hidden: int = Field(default=256, gt=0)


class GraphGpsBeatEncoderConfig(BaseModel):
    """Knobs for ``beat_encoder.method='graph_gps'`` (parallel GINE + time-biased attention)."""

    model_config = ConfigDict(extra="forbid")

    mlp_hidden: int = Field(default=256, gt=0)
    heads: int = Field(default=4, gt=0)
    attn_dropout: float | None = Field(default=None, ge=0.0, lt=1.0)
    layerscale_init: float = Field(default=0.1, gt=0.0, allow_inf_nan=False)
    ffn_mult: float = Field(default=2.0, gt=0.0, allow_inf_nan=False)


class BeatEncoderConfig(BaseModel):
    """Beat-encoder selection plus the knobs the selection reads.

    Omitting the matching sub-config uses the defaults of
    :class:`models.hier_model.LynxECGModel`.
    """

    model_config = ConfigDict(extra="forbid")

    method: BeatEncoder = "graph_gps"
    layers: int = Field(default=3, gt=0)
    gine: MlpBeatEncoderConfig | None = None
    graph_gps: GraphGpsBeatEncoderConfig | None = None

    @model_validator(mode="after")
    def _validate_method_subconfig(self) -> BeatEncoderConfig:
        for name in ("gine", "graph_gps"):
            if name != self.method and getattr(self, name) is not None:
                raise ValueError(
                    f"beat_encoder method={self.method!r} does not accept a {name!r} sub-config"
                )
        return self

    @property
    def mlp_hidden(self) -> int | None:
        if self.method == "gine":
            return self.gine.mlp_hidden if self.gine is not None else None
        if self.method == "graph_gps":
            return self.graph_gps.mlp_hidden if self.graph_gps is not None else None
        return None

    @property
    def heads(self) -> int | None:
        if self.method == "graph_gps" and self.graph_gps is not None:
            return self.graph_gps.heads
        return None


class ModelConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    hidden_channels: int = Field(default=128, gt=0)
    in_channels: int = Field(default=2, gt=0)
    edge_dim: int = Field(default=2, gt=0)
    beat_encoder: BeatEncoderConfig = Field(default_factory=BeatEncoderConfig)
    dropout: float = Field(default=0.10, ge=0.0, le=1.0)
    head_hidden_multiplier: float = Field(default=0.5, gt=0.0)
    head_dropout: float = Field(default=0.04, ge=0.0, le=1.0)
    node_rpeak_time: bool = Field(
        default=True,
        description="Append the node time relative to its beat's R peak (s) to the node inputs.",
    )
    node_geom_features: bool | None = Field(
        default=None,
        description=(
            "Append on-the-fly per-node waveform geometry (left/right asinh slopes and local "
            "log node spacing) to the node inputs. Needs node_rpeak_time."
        ),
    )
    phase1_readout: Literal["mean", "regional", "regional_v2"] = Field(
        default="regional_v2",
        description=(
            "Beat embedding from its node embeddings. mean: mean pool. regional: mean pools "
            "over the R-relative windows PR, QRS and ST-T, an attention pool and a max pool, "
            "concatenated and projected to hidden_channels. regional_v2: splits the PR window "
            "into extended early-PR [-0.55, -0.22) and normal-PR [-0.22, -0.06)."
        ),
    )
    axial_layers: int = Field(default=2, gt=0)
    axial_lead_layers: int = Field(default=1, ge=0)
    axial_heads: int = Field(default=4, gt=0)
    axial_dropout: float | None = Field(
        default=None,
        ge=0.0,
        lt=1.0,
        description=(
            "Dropout of the Pre-Norm beat and lead transformer layers. Unset: uses dropout."
        ),
    )
    global_rhythm_features: bool | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
        description=(
            "Inject exam-level rhythm summary features (median/p10/p90 HR, RR CV, RMSSD, "
            "beat count, span) before lead attention."
        ),
    )

    @property
    def beat_timing(self) -> bool:
        """True: BeatLeadTransformer always reads per-beat timing inputs."""
        return True

    @model_validator(mode="after")
    def _heads_divide_hidden(self) -> ModelConfig:
        if self.phase1_readout in ("regional", "regional_v2") and not self.node_rpeak_time:
            raise ValueError(f"phase1_readout={self.phase1_readout!r} needs node_rpeak_time")
        if self.node_geom_features and not self.node_rpeak_time:
            raise ValueError("node_geom_features needs node_rpeak_time")
        if self.beat_encoder.method == "graph_gps" and not self.node_rpeak_time:
            raise ValueError("beat_encoder method='graph_gps' needs node_rpeak_time")
        if self.hidden_channels % self.axial_heads != 0:
            raise ValueError(
                f"hidden_channels ({self.hidden_channels}) must be divisible by "
                f"axial_heads ({self.axial_heads})"
            )
        beat_heads = self.beat_encoder.heads
        if beat_heads is not None and self.hidden_channels % beat_heads != 0:
            raise ValueError(
                f"hidden_channels ({self.hidden_channels}) must be divisible by "
                f"beat_encoder.{self.beat_encoder.method}.heads ({beat_heads})"
            )
        if self.beat_encoder.method == "graph_gps":
            eff_heads = 4 if beat_heads is None else beat_heads
            if beat_heads is None and self.hidden_channels % eff_heads != 0:
                raise ValueError(
                    f"hidden_channels ({self.hidden_channels}) must be divisible by "
                    f"beat_encoder.graph_gps.heads ({eff_heads})"
                )
            if (self.hidden_channels // eff_heads) % 2 != 0:
                raise ValueError(
                    f"beat_encoder.graph_gps head_dim ({self.hidden_channels // eff_heads}) "
                    "must be even for Continuous-Time RoPE"
                )
        return self

    def build(self, *, num_classes: int, num_leads: int) -> LynxECGModel:
        """Instantiate the :class:`LynxECGModel` this config describes.

        Device placement and DDP wrapping stay with the caller
        (``.to(device)`` / :func:`training.ddp.wrap_model`).
        """
        from models.hier_model import LynxECGModel

        beat = self.beat_encoder
        beat_kwargs: dict[str, Any] = {
            "beat_encoder": beat.method,
            "beat_encoder_layers": beat.layers,
        }
        if beat.mlp_hidden is not None:
            beat_kwargs["beat_encoder_mlp_hidden"] = beat.mlp_hidden
        if beat.heads is not None:
            beat_kwargs["beat_encoder_heads"] = beat.heads
        if beat.method == "graph_gps" and beat.graph_gps is not None:
            gps = beat.graph_gps
            if gps.attn_dropout is not None:
                beat_kwargs["beat_encoder_attn_dropout"] = gps.attn_dropout
            beat_kwargs["beat_encoder_layerscale_init"] = gps.layerscale_init
            beat_kwargs["beat_encoder_ffn_mult"] = gps.ffn_mult

        return LynxECGModel(
            num_classes=num_classes,
            num_leads=num_leads,
            **beat_kwargs,
            **self.model_dump(exclude={"beat_encoder"}),
        )


class OptimConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    epochs: int = Field(default=50, gt=0)
    batch_size: int = Field(default=8, gt=0)
    eval_batch_size: int | None = Field(
        default=None,
        gt=0,
        description=(
            "Batch size for the val/test loaders. Evaluation runs without "
            "backward, so it tolerates a much larger batch than training on "
            "the same VRAM. None = same as batch_size."
        ),
    )
    gradient_accumulation_steps: int = Field(
        default=1,
        gt=0,
        description=(
            "Number of memory-limited micro-batches whose gradients are "
            "accumulated before a single optimizer step, so the effective "
            "batch size is ``batch_size * gradient_accumulation_steps``. Lets a "
            "GPU that only fits ``batch_size`` examples reproduce the effective "
            "batch size of a larger reference run. Micro-batch gradients are "
            "averaged by example count (not by micro-batch count), so a full "
            "window is mathematically equivalent to one forward/backward over "
            "the concatenated examples; the trailing partial window (when an "
            "epoch's micro-batch count is not a multiple of this value) still "
            "gets exactly one gradient-clip + optimizer step. Default 1 = no "
            "accumulation (standard one optimizer step per micro-batch)."
        ),
    )
    lr: float = Field(default=1.28e-4, gt=0.0)
    weight_decay: float = Field(default=6e-5, ge=0.0)
    early_stop_patience: int = Field(default=10, gt=0)
    scheduler_patience: int = Field(default=2, ge=0)
    scheduler_factor: float = Field(default=0.5, gt=0.0, lt=1.0)
    eval_val_every_epochs: int = Field(default=1, gt=0)
    grad_clip_norm: float | None = Field(default=1.0)

    @model_validator(mode="after")
    def _validate_grad_clip(self) -> OptimConfig:
        if self.grad_clip_norm is not None and (
            not math.isfinite(self.grad_clip_norm) or self.grad_clip_norm <= 0
        ):
            raise ValueError(
                f"grad_clip_norm must be > 0 and finite, or None (off), got {self.grad_clip_norm}"
            )
        return self

    compile: bool = Field(
        default=False,
        description=(
            "torch.compile(dynamic=True) the model for training and eval. "
            "dynamic=True because batch node/edge counts vary; the first few "
            "steps pay one-off compilation latency."
        ),
    )
    log_every_steps: int = Field(default=50, gt=0)
    num_workers: int = Field(default=2, ge=0)
    shuffle_block_exams: int | None = Field(
        default=65536,
        gt=0,
        description=(
            "Locality window (in exams) for the train shuffle: every epoch visits "
            "every train exam once, with block order and within-block order "
            "shuffled so HDF5 reads stay page-cache friendly. None = fully random "
            "shuffle."
        ),
    )
    seed: int = 42
    schedule: Literal["plateau", "cosine"] = Field(
        default="plateau",
        description=(
            "plateau: ReduceLROnPlateau on val macro F1 after each epoch. cosine: linear "
            "warmup over warmup_epochs, then cosine decay to 0 at the last step, stepped "
            "after each optimizer step."
        ),
    )
    warmup_epochs: float = Field(default=0.0, ge=0.0)
    ema_decay: float | None = Field(
        default=None,
        gt=0.0,
        lt=1.0,
        description=(
            "Exponential moving average of the weights, updated after each optimizer step. "
            "Validation, threshold tuning and the checkpoints use the averaged weights. "
            "None = off."
        ),
    )

    @model_validator(mode="after")
    def _warmup_needs_cosine(self) -> OptimConfig:
        if self.warmup_epochs > 0 and self.schedule != "cosine":
            raise ValueError("warmup_epochs needs schedule='cosine'")
        return self


class DDPConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    launcher: Literal["single", "ddp"] = "single"
    gpus: int = Field(default=1, gt=0)


class SubgraphRepresentationConfig(BaseModel):
    """Load-time beat-graph topology and edge-feature policy.

    The defaults name the canonical loader behavior explicitly: use the
    stored visibility edges and derive ``delta_t``/``delta_y`` from
    their endpoints.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    adjacency: Literal["stored_visibility", "temporal_chain", "dual_visibility"] = (
        "stored_visibility"
    )
    edge_attributes: Literal["derived", "zero"] = "derived"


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
    """How each training epoch draws exams from the train split.

    * ``mode="natural"`` (default): every train exam once per epoch, at the
      natural class prevalence.
    * ``mode="dynamic_pos_neg"``: every positive train exam plus a fresh sample
      of ``n_neg`` negatives (exams with no positive class), drawn without
      replacement each epoch.

      With ``cyclic_ipw=True``, take successive windows of one shuffled
      negative pool and correct the training BCE for inclusion probability.

    Both modes tune per-class thresholds on the same validation split.
    """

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
    test_dataset_path: str | None = Field(
        description=(
            "Test HDF5 scored once with best_f1_val.pt after training. null skips the "
            "test pass, for runs that must not see a test set (hyperparameter search)."
        )
    )
    split: SplitName = Field(
        description=(
            "How the run divides the training HDF5. split_paper and split_patient_free "
            "read their CSV from split_paths. split_normal draws 80/10/10 train/val/test "
            "by exam with optim.seed; see training.splits."
        )
    )
    split_paths: dict[FileSplitName, str] = Field(
        default_factory=dict,
        description=(
            "CSV, plain or gzip, of each file split, with the columns exam_id and split "
            "(train, val, or test for held-out exams). LYNX-ECG and the baselines read "
            "the same file."
        ),
    )
    results_dir: str = "results"
    symmetrize_edges: bool = False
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
    p = Path(path)
    with p.open("r") as f:
        data = json.load(f)
    return TrainPreset.model_validate(data)
