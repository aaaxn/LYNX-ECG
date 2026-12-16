from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn

from models.hier_model import ModelOutput
from training.splits import PART_TRAIN, SplitRecord, exam_ids_sha256

OTHER_FILE_SPLIT_RECORD = SplitRecord(
    name="split_paper",
    sorted_exam_ids_sha256=exam_ids_sha256(np.array(["exam of another file"])),
    part=np.array([PART_TRAIN], dtype=np.uint8),
)
"""Split record of a training file that no test HDF5 matches, so a test file is scored whole."""


@dataclass
class MinimalBatch:
    y: torch.Tensor

    def __post_init__(self) -> None:
        self.x = torch.zeros(1, 2)
        self.edge_index = torch.empty((2, 0), dtype=torch.long)
        self.edge_attr = torch.empty((0, 2))
        self.subgraph_node_batch = torch.zeros(1, dtype=torch.long)
        self.super_edge_index = torch.empty((2, 0), dtype=torch.long)
        self.super_edge_step = torch.empty(0, dtype=torch.long)
        self.subgraph_lead = torch.zeros(1, dtype=torch.long)
        self.subgraph_exam = torch.zeros(1, dtype=torch.long)
        self.subgraph_beat = torch.zeros(1, dtype=torch.long)
        self.num_graphs = 1

    def to(self, device: torch.device, non_blocking: bool = False) -> MinimalBatch:
        del non_blocking
        for name, value in vars(self).items():
            if torch.is_tensor(value):
                setattr(self, name, value.to(device))
        return self


class MinimalModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self._dummy = nn.Parameter(torch.zeros(1))

    def forward(self, **kwargs) -> ModelOutput:
        batch_size = int(kwargs["batch_size"])
        logits = torch.zeros(batch_size, 2) + self._dummy * 0
        return ModelOutput(
            logits=logits,
        )
