"""Passive EMA (exponential moving average) tracking of model weights.

Motivation: runs with identical config *and* seed land in a good or a
calibration-collapsed mode decided purely by run-to-run nondeterminism, and
the collapse is invisible to every val statistic. Weight averaging flattens
the end-of-training weight trajectory, the standard remedy when final-model
calibration is trajectory-noise dominated.

:class:`EmaTracker` is deliberately passive: it never influences training.
The loop updates it after each optimizer step and evaluates the averaged
copy as a separate metric stream (``val_ema/*``), so a single run yields a
paired raw-vs-EMA comparison under the same nondeterminism draw.
"""

from __future__ import annotations

import torch.nn as nn
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

from training.checkpoint import unwrap_model


class EmaTracker:
    """Maintain an EMA copy of a model's parameters (and buffers).

    The first :meth:`update` copies the current weights; each subsequent one
    applies ``ema = decay * ema + (1 - decay) * current`` in a single
    multi-tensor op. The averaged copy is a deep copy of the bare module on
    the same device, so it can be evaluated and checkpointed directly.

    ``use_buffers=True`` folds non-parameter state into the average as well
    (the current model only has LayerNorm, which is buffer-free, but this
    keeps the averaged module self-contained if a future revision adds
    running statistics).

    Under DDP every rank tracks an identical copy (parameters are already
    synchronized when :meth:`update` runs), so the DDP-aware evaluation path
    works on it unchanged. Under ``torch.compile`` the tracked copy is the
    *uncompiled* base module; its evaluation runs eager, which is acceptable
    for the small val split.
    """

    def __init__(self, model: nn.Module, decay: float) -> None:
        base = unwrap_model(model)
        self._averaged = AveragedModel(
            base, multi_avg_fn=get_ema_multi_avg_fn(decay), use_buffers=True
        )

    def update(self, model: nn.Module) -> None:
        """Fold the model's current weights into the running average."""
        self._averaged.update_parameters(unwrap_model(model))

    @property
    def module(self) -> nn.Module:
        """The averaged bare module. Evaluate and checkpoint this."""
        return self._averaged.module
