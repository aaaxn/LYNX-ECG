from __future__ import annotations

import pytest
import torch

from ecg_checkpoint_io import map_tensor_leaves

pytestmark = pytest.mark.unit


def _nested_payload() -> dict:
    return {
        "model_state": {"weight": torch.ones(2), "bias": torch.zeros(3)},
        "optimizer_state": {
            "state": {0: {"exp_avg": torch.full((2,), 2.0), "step": 7}},
            "param_groups": [{"lr": 1e-3, "params": [0]}],
        },
        "history": [torch.tensor([1.0]), (torch.tensor([2.0]), "label")],
        "epoch": 3,
        "note": None,
    }


class TestMapTensorLeaves:
    def test_applies_fn_to_every_tensor(self):
        payload = _nested_payload()
        mapped = map_tensor_leaves(payload, lambda tensor: tensor + 1)
        assert torch.equal(mapped["model_state"]["weight"], torch.full((2,), 2.0))
        assert torch.equal(mapped["model_state"]["bias"], torch.ones(3))
        assert torch.equal(mapped["optimizer_state"]["state"][0]["exp_avg"], torch.full((2,), 3.0))
        assert torch.equal(mapped["history"][0], torch.tensor([2.0]))
        assert torch.equal(mapped["history"][1][0], torch.tensor([3.0]))
