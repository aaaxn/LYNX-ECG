"""Binary multi-label focal loss for use with raw logits.

Focal loss (Lin et al., 2017) reshapes the standard binary cross-entropy by
multiplying by a modulating factor ``(1 - p_t) ** gamma`` so that
well-classified examples (``p_t -> 1``) contribute less to the loss while
hard examples (``p_t -> 0``) dominate. For class-imbalanced multi-label
problems, this is an alternative to ``BCEWithLogitsLoss(pos_weight=...)``:
both reweight positives, but focal does it dynamically per-example based
on the current prediction confidence, not statically by class frequency.

The implementation mirrors the standard PyTorch ``F.binary_cross_entropy_with_logits``
contract: takes logits + targets, supports ``reduction in {"none", "mean", "sum"}``,
and is numerically stable. We derive ``(1 - p_t)`` from the stable BCE term
via ``-torch.expm1(-bce_per)`` (algebraically identical, but uses the
autocast-promoted fp32 BCE result instead of a second ``sigmoid(logits)``
pass that would saturate at ``|logits| >= 7`` under bfloat16 autocast and
silently zero the modulating factor for easy examples).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F  # noqa: N812


def focal_loss_with_logits(
    logits: torch.Tensor,
    target: torch.Tensor,
    *,
    gamma: float = 2.0,
    alpha: float | torch.Tensor | None = None,
    reduction: str = "mean",
) -> torch.Tensor:
    """Binary focal loss on logits.

    Args:
        logits: raw logits, any shape.
        target: same shape as ``logits``, values in {0, 1} (or soft in [0, 1]).
        gamma: focusing parameter (``gamma >= 0``). ``gamma == 0`` is plain BCE.
        alpha: optional class weighting. ``None`` disables alpha. A scalar
            applies a single weight uniformly. A 1-D tensor of length equal
            to the size of the last dimension applies a per-class weight.
        reduction: ``"none"``, ``"mean"``, or ``"sum"``.

    Returns:
        Tensor of per-element losses (``reduction="none"``) or a scalar.
    """
    if gamma < 0.0:
        raise ValueError(f"gamma must be >= 0, got {gamma}")
    if reduction not in ("none", "mean", "sum"):
        raise ValueError(f"unknown reduction {reduction!r}")
    bce_per = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    if gamma > 0.0:
        # BCE of a confident correct prediction rounds to exactly 0, and the
        # derivative of x**gamma at 0 is infinite for gamma < 1, so the backward
        # pass gives 0 * inf = NaN. The clamp changes no value at or above the
        # smallest normal float and keeps that gradient finite.
        one_minus_p_t = (-torch.expm1(-bce_per)).clamp_min(torch.finfo(bce_per.dtype).tiny)
        bce_per = one_minus_p_t.pow(gamma) * bce_per
    if alpha is not None:
        if isinstance(alpha, torch.Tensor):
            if alpha.ndim != 1 or alpha.shape[0] != logits.shape[-1]:
                raise ValueError(
                    f"per-class alpha must be 1-D with length {logits.shape[-1]}, "
                    f"got shape {tuple(alpha.shape)}"
                )
            if not torch.isfinite(alpha).all():
                raise ValueError(
                    f"per-class alpha must be finite (no NaN / inf), got {alpha.tolist()}"
                )
            if (alpha < 0).any() or (alpha > 1).any():
                raise ValueError(f"per-class alpha entries must be in [0, 1], got {alpha.tolist()}")
            alpha_b = alpha.to(dtype=bce_per.dtype, device=bce_per.device)
            shape = [1] * (logits.ndim - 1) + [-1]
            alpha_b = alpha_b.view(*shape)
        else:
            a = float(alpha)
            if not 0.0 <= a <= 1.0:
                raise ValueError(f"scalar alpha must be in [0, 1], got {a}")
            alpha_b = a
        alpha_t = alpha_b * target + (1.0 - alpha_b) * (1.0 - target)
        bce_per = alpha_t * bce_per
    loss = bce_per
    if reduction == "none":
        return loss
    if reduction == "mean":
        return loss.mean()
    return loss.sum()
