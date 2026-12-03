"""Pydantic v2 model for the training-stack JSON config (``extra='forbid'``).

Mirrors ``configs/dataset/<preset>.json`` ergonomics: one JSON file under
``configs/train/`` is the source of truth for a run; CLI flags only override
discrete fields. Cross-field rules go in ``model_validator(mode='after')``
so typos and conflicting combinations fail at load time, not deep inside the
training loop.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, get_args

from pydantic import BaseModel, ConfigDict, Field, model_validator

from config.vocabulary import BeatEncoder, FileSplitName, SplitName

if TYPE_CHECKING:
    from models.hier_model import HierGNNModel


class MlpBeatEncoderConfig(BaseModel):
    """Knobs read only by the MLP-based beat encoders (``gine``, ``gin``)."""

    model_config = ConfigDict(extra="forbid")

    mlp_hidden: int = Field(default=256, gt=0)


class Gatv2BeatEncoderConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    heads: int = Field(default=4, gt=0)


class BeatEncoderConfig(BaseModel):
    """Beat-encoder selection plus exactly the knobs the selection reads.

    Follows the ``node_reduction`` convention:
    a ``method`` discriminator with per-method sub-configs, so a knob that the
    chosen encoder cannot read is a load-time error instead of a silently dead
    field. ``gcn`` deliberately has no sub-config, since it has no knobs beyond the
    shared ``layers``.

    Omitting the matching sub-config means "use the model's own defaults"; the
    numbers themselves live on :class:`models.hier_model.HierGNNModel`, never
    duplicated here.
    """

    model_config = ConfigDict(extra="forbid")

    method: BeatEncoder = "gine"
    layers: int = Field(default=3, gt=0)
    gine: MlpBeatEncoderConfig | None = None
    gin: MlpBeatEncoderConfig | None = None
    gatv2: Gatv2BeatEncoderConfig | None = None

    @model_validator(mode="after")
    def _validate_method_subconfig(self) -> BeatEncoderConfig:
        for name in ("gine", "gin", "gatv2"):
            if name != self.method and getattr(self, name) is not None:
                raise ValueError(
                    f"beat_encoder method={self.method!r} does not accept a {name!r} sub-config"
                )
        return self

    @property
    def mlp_hidden(self) -> int | None:
        if self.method == "gine":
            return self.gine.mlp_hidden if self.gine is not None else None
        if self.method == "gin":
            return self.gin.mlp_hidden if self.gin is not None else None
        return None

    @property
    def heads(self) -> int | None:
        if self.method == "gatv2" and self.gatv2 is not None:
            return self.gatv2.heads
        return None


class ModelConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    hidden_channels: int = Field(default=128, gt=0)
    in_channels: int = Field(default=2, gt=0)
    edge_dim: int = Field(default=2, gt=0)
    beat_encoder: BeatEncoderConfig = Field(default_factory=BeatEncoderConfig)
    dropout: float = Field(default=0.10, ge=0.0, le=1.0)
    gatv2_heads: int = Field(default=4, gt=0)
    gatv2_layers: int = Field(default=2, gt=0)
    gatv2_max_edge_step: int = Field(default=1, gt=0)
    gatv2_edge_step_mode: Literal["signed", "unsigned"] = "signed"
    head_hidden_multiplier: float = Field(default=0.5, gt=0.0)
    head_dropout: float = Field(default=0.04, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _heads_divide_hidden(self) -> ModelConfig:
        if self.hidden_channels % self.gatv2_heads != 0:
            raise ValueError(
                f"hidden_channels ({self.hidden_channels}) must be divisible by "
                f"gatv2_heads ({self.gatv2_heads})"
            )
        beat_heads = self.beat_encoder.heads
        if beat_heads is not None and self.hidden_channels % beat_heads != 0:
            raise ValueError(
                f"hidden_channels ({self.hidden_channels}) must be divisible by "
                f"beat_encoder.gatv2.heads ({beat_heads})"
            )
        return self

    def build(self, *, num_classes: int, num_leads: int) -> HierGNNModel:
        """Instantiate the :class:`HierGNNModel` this config describes.

        Flat fields pass through by name. Those field names ARE the
        constructor parameter names (enforced by a unit test), so adding a
        plain hyperparameter is one config field plus one constructor
        parameter with no third re-typing in between.

        The nested ``beat_encoder`` field presents a
        method-plus-sub-config surface to the JSON preset, while the model
        keeps a flat signature (and therefore a flat, stable ``hparams`` /
        checkpoint payload). Knobs the selected encoder cannot read are simply
        not passed, so the model's own defaults land in ``hparams`` and no
        default value is duplicated into the config layer.

        Device placement and DDP wrapping stay with the caller
        (``.to(device)`` / :func:`training.ddp.wrap_model`): the config
        describes an architecture, not a runtime.
        """
        from models.hier_model import HierGNNModel

        beat = self.beat_encoder
        beat_kwargs: dict[str, Any] = {
            "beat_encoder": beat.method,
            "beat_encoder_layers": beat.layers,
        }
        if beat.mlp_hidden is not None:
            beat_kwargs["beat_encoder_mlp_hidden"] = beat.mlp_hidden
        if beat.heads is not None:
            beat_kwargs["beat_encoder_heads"] = beat.heads

        return HierGNNModel(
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
    ema_decay: float | None = Field(
        default=None,
        description=(
            "Per-step EMA decay in (0, 1) for a passively tracked averaged "
            "copy of the model weights (e.g. 0.999). Adds a `val_ema/*` eval "
            "stream and a best_f1_val_ema.pt checkpoint; the raw-weights "
            "protocol (early stop, LR scheduler, best_f1_val.pt) is "
            "unchanged. None = off."
        ),
    )

    @model_validator(mode="after")
    def _validate_ema_decay(self) -> OptimConfig:
        if self.ema_decay is not None and (
            not math.isfinite(self.ema_decay) or not 0.0 < self.ema_decay < 1.0
        ):
            raise ValueError(
                f"ema_decay must be in the open interval (0, 1) or None (off), got {self.ema_decay}"
            )
        return self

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


class DDPConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    launcher: Literal["single", "ddp"] = "single"
    gpus: int = Field(default=1, gt=0)


class LossConfig(BaseModel):
    """Per-run loss specification.

    Two ``type`` modes (mutually exclusive, one reweighting recipe at a
    time, never both):

    * ``type="bce"`` (default). ``nn.BCEWithLogitsLoss`` with optional
      per-class ``pos_weight``. ``pos_weight`` may be ``"none"``,
      ``"inv_freq"``, ``"sqrt_inv_freq"``, or an explicit ``list[float]``.
      ``gamma`` and ``alpha`` are forbidden.

    * ``type="focal"``. Binary multi-label focal loss (Lin et al., 2017)
      with focusing parameter ``gamma >= 0`` and optional ``alpha``
      (scalar in ``[0, 1]`` or per-class ``list[float]``). ``pos_weight``
      is forbidden.

    All runtime tensors are materialized in the training CLI from TRAIN
    counts only, never from val/test prevalence.
    """

    model_config = ConfigDict(extra="forbid")

    type: Literal["bce", "focal"] = "bce"
    pos_weight: Literal["none", "inv_freq", "sqrt_inv_freq"] | list[float] = "none"
    gamma: float | None = None
    alpha: float | list[float] | None = None

    @model_validator(mode="after")
    def _validate(self) -> LossConfig:
        if self.type == "bce":
            if self.gamma is not None:
                raise ValueError("type='bce' does not accept gamma (focal-loss only)")
            if self.alpha is not None:
                raise ValueError("type='bce' does not accept alpha (focal-loss only)")
            self._validate_pos_weight_list()
            return self
        if self.pos_weight != "none":
            raise ValueError("type='focal' does not accept pos_weight (mutually exclusive)")
        if self.gamma is None:
            raise ValueError("type='focal' requires gamma >= 0")
        if not math.isfinite(self.gamma) or self.gamma < 0:
            raise ValueError(f"gamma must be >= 0 and finite, got {self.gamma}")
        self._validate_alpha()
        return self

    def _validate_pos_weight_list(self) -> None:
        if not isinstance(self.pos_weight, list):
            return
        if not self.pos_weight:
            raise ValueError("pos_weight list must be non-empty")
        for v in self.pos_weight:
            if not isinstance(v, (int, float)) or isinstance(v, bool):
                raise ValueError(
                    f"pos_weight list entries must be ints/floats, got {self.pos_weight}"
                )
            if not math.isfinite(float(v)):
                raise ValueError(
                    f"pos_weight list entries must be finite (no NaN / inf), got {self.pos_weight}"
                )
            if float(v) <= 0:
                raise ValueError(
                    f"pos_weight list entries must be strictly positive, got {self.pos_weight}"
                )

    def _validate_alpha(self) -> None:
        if self.alpha is None:
            return
        if isinstance(self.alpha, list):
            if not self.alpha:
                raise ValueError("alpha list must be non-empty")
            for v in self.alpha:
                if not isinstance(v, (int, float)) or isinstance(v, bool):
                    raise ValueError(f"alpha list entries must be ints/floats, got {self.alpha}")
                if not math.isfinite(float(v)):
                    raise ValueError(
                        f"alpha list entries must be finite (no NaN / inf), got {self.alpha}"
                    )
                if not 0.0 <= float(v) <= 1.0:
                    raise ValueError(f"alpha list entries must be in [0, 1], got {self.alpha}")
            return
        a = float(self.alpha)
        if not math.isfinite(a):
            raise ValueError(f"scalar alpha must be finite, got {self.alpha}")
        if not 0.0 <= a <= 1.0:
            raise ValueError(f"scalar alpha must be in [0, 1], got {a}")


class SubgraphRepresentationConfig(BaseModel):
    """Load-time beat-graph topology and edge-feature policy.

    The defaults name the canonical loader behavior explicitly: use the
    stored visibility edges and derive ``delta_t``/``delta_y`` from
    their endpoints. Keeping the two factors together prevents a caller from
    changing one split or checkpoint consumer without the other.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    adjacency: Literal["stored_visibility", "temporal_chain"] = "stored_visibility"
    edge_attributes: Literal["derived", "zero"] = "derived"


class SamplingConfig(BaseModel):
    """How each training epoch draws exams from the train split.

    * ``mode="natural"`` (default): every train exam once per epoch, at the
      natural class prevalence.
    * ``mode="dynamic_pos_neg"``: every positive train exam plus a fresh sample
      of ``n_neg`` negatives (exams with no positive class), drawn without
      replacement each epoch. This is the protocol of *An Empirical Comparison
      of ECG Foundation Models Across Modalities* (§3.3).

    Both modes tune per-class thresholds on the same validation split.
    """

    model_config = ConfigDict(extra="forbid")

    mode: Literal["natural", "dynamic_pos_neg"] = "natural"
    n_neg: int | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def _n_neg_matches_mode(self) -> SamplingConfig:
        if self.mode == "dynamic_pos_neg" and self.n_neg is None:
            raise ValueError("mode='dynamic_pos_neg' requires n_neg (negatives per epoch)")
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
    loss: LossConfig = Field(default_factory=LossConfig)
    sampling: SamplingConfig = Field(default_factory=SamplingConfig)

    @model_validator(mode="after")
    def _file_split_has_path(self) -> TrainPreset:
        if self.split in get_args(FileSplitName) and self.split not in self.split_paths:
            raise ValueError(f"split={self.split!r} needs a CSV in split_paths[{self.split!r}]")
        return self


def load_train_preset(path: Path | str) -> TrainPreset:
    """Load and validate a JSON training preset.

    There is one schema, and every preset on disk is written in it. A file in
    any older shape fails ``extra='forbid'`` by name. No version tag or
    migration path stands between the file and what it means.
    """
    p = Path(path)
    with p.open("r") as f:
        data = json.load(f)
    return TrainPreset.model_validate(data)
