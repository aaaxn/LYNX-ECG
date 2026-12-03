"""Build the train-loop loss criterion from a :class:`LossConfig`.

Single dispatcher from declarative ``preset.loss`` to a runtime callable
``(logits, target) -> scalar loss``. Two flavors:

* ``type="bce"`` -> ``nn.BCEWithLogitsLoss`` with optional per-class
  ``pos_weight`` derived from TRAIN counts only.
* ``type="focal"`` -> binary multi-label focal loss with ``gamma`` and
  optional scalar / per-class ``alpha``.

This lives outside the CLI so the train-loop loss is never silently
downgraded to unweighted BCE.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import torch
import torch.nn as nn

from config.train_models import LossConfig
from training import ddp
from training.focal_loss import focal_loss_with_logits
from training.loss_weights import compute_pos_weight


def build_train_criterion(
    *,
    loss_cfg: LossConfig,
    train_pos_counts: np.ndarray,
    train_total: int,
    device: torch.device,
) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
    """Return the loss callable to pass into ``training.train.train``.

    Returns one of:
      * an ``nn.BCEWithLogitsLoss`` instance (with optional ``pos_weight``), or
      * a closure wrapping :func:`focal_loss_with_logits` with ``gamma`` and
        an optional ``alpha`` (scalar or per-class tensor on ``device``).

    Raises ``ValueError`` for any combination not already caught by
    :class:`LossConfig`'s validator (e.g. per-class alpha list length not
    matching the active train split's number of classes).
    """
    if loss_cfg.type == "bce":
        pos_w_np = compute_pos_weight(
            pos_counts=train_pos_counts,
            total=train_total,
            policy=loss_cfg.pos_weight,
        )
        pos_w_tensor: torch.Tensor | None = (
            torch.from_numpy(pos_w_np).to(device=device, dtype=torch.float32)
            if pos_w_np is not None
            else None
        )
        if pos_w_np is not None and ddp.is_main_process():
            rounded = [round(float(v), 4) for v in pos_w_np.tolist()]
            print(
                f"[train] loss=bce pos_weight(policy={loss_cfg.pos_weight!r}): {rounded}",
                flush=True,
            )
        return nn.BCEWithLogitsLoss(pos_weight=pos_w_tensor)

    assert loss_cfg.gamma is not None
    gamma = float(loss_cfg.gamma)
    if isinstance(loss_cfg.alpha, list):
        if len(loss_cfg.alpha) != train_pos_counts.shape[0]:
            raise ValueError(
                f"loss.alpha list length ({len(loss_cfg.alpha)}) must match "
                f"the number of classes ({train_pos_counts.shape[0]})"
            )
        alpha_tensor: torch.Tensor | float | None = torch.tensor(
            loss_cfg.alpha, dtype=torch.float32, device=device
        )
    elif loss_cfg.alpha is not None:
        alpha_tensor = float(loss_cfg.alpha)
    else:
        alpha_tensor = None
    if ddp.is_main_process():
        alpha_str: object
        if alpha_tensor is None:
            alpha_str = None
        elif isinstance(alpha_tensor, torch.Tensor):
            alpha_str = alpha_tensor.tolist()
        else:
            alpha_str = alpha_tensor
        print(f"[train] loss=focal gamma={gamma} alpha={alpha_str}", flush=True)

    def _focal_criterion(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return focal_loss_with_logits(
            logits, target, gamma=gamma, alpha=alpha_tensor, reduction="mean"
        )

    return _focal_criterion
