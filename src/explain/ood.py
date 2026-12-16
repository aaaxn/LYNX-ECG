"""Distance of an exam from the validation exams in the space of the lead tokens.

The lead tokens are the per-lead embeddings that enter the lead layers
(:func:`explain.lead_game.lead_tokens`). For each lead the reference is a
Gaussian fitted on validation exams; an exam's distance is the mean over its
present leads of the Mahalanobis distance of its token. Every intervention is
scored on this one scale, beside intact exams.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor


@dataclass(frozen=True)
class LeadTokenReference:
    mean: Tensor
    precision: Tensor

    @classmethod
    def fit(
        cls, tokens: np.ndarray, present: np.ndarray, ridge: float = 1e-3
    ) -> LeadTokenReference:
        """Per-lead mean and inverse covariance from ``tokens`` ``[E, L, H]``; the
        covariance gets ``ridge`` times its mean variance on the diagonal."""
        num_leads, hidden = tokens.shape[1], tokens.shape[2]
        mean = np.zeros((num_leads, hidden))
        precision = np.zeros((num_leads, hidden, hidden))
        for lead in range(num_leads):
            x = tokens[present[:, lead], lead].astype(np.float64)
            mean[lead] = x.mean(0)
            cov = np.cov(x, rowvar=False)
            cov += ridge * np.trace(cov) / hidden * np.eye(hidden)
            precision[lead] = np.linalg.inv(cov)
        return cls(torch.from_numpy(mean).float(), torch.from_numpy(precision).float())

    def save(self, path: Path) -> None:
        np.savez(path, mean=self.mean.numpy(), precision=self.precision.numpy())

    @classmethod
    def load(cls, path: Path, device: torch.device) -> LeadTokenReference:
        data = np.load(path)
        return cls(
            torch.from_numpy(data["mean"]).to(device),
            torch.from_numpy(data["precision"]).to(device),
        )

    def distance(self, tokens: Tensor, present: Tensor) -> Tensor:
        """``[B]`` mean Mahalanobis distance over the present leads of each exam."""
        diff = tokens.float() - self.mean
        d2 = torch.einsum("blh,lhk,blk->bl", diff, self.precision, diff).clamp(min=0)
        d = d2.sqrt() * present
        return d.sum(1) / present.sum(1).clamp(min=1)
