from __future__ import annotations

import pytest
import torch

from ecg_checkpoint_io import iter_tensor_leaves, map_tensor_leaves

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

    def test_preserves_container_shapes_and_non_tensor_leaves(self):
        payload = _nested_payload()
        mapped = map_tensor_leaves(payload, lambda tensor: tensor)
        assert isinstance(mapped, dict)
        assert isinstance(mapped["optimizer_state"]["param_groups"], list)
        assert isinstance(mapped["history"][1], tuple)
        assert mapped["optimizer_state"]["state"][0]["step"] == 7
        assert mapped["epoch"] == 3
        assert mapped["note"] is None
        assert mapped["history"][1][1] == "label"

    def test_does_not_mutate_the_original(self):
        payload = _nested_payload()
        original_weight = payload["model_state"]["weight"].clone()
        map_tensor_leaves(payload, lambda tensor: tensor * 10)
        assert torch.equal(payload["model_state"]["weight"], original_weight)


class TestIterTensorLeaves:
    def test_yields_every_tensor_exactly_once(self):
        payload = _nested_payload()
        leaves = list(iter_tensor_leaves(payload))
        assert len(leaves) == 5
        expected_ids = {
            id(payload["model_state"]["weight"]),
            id(payload["model_state"]["bias"]),
            id(payload["optimizer_state"]["state"][0]["exp_avg"]),
            id(payload["history"][0]),
            id(payload["history"][1][0]),
        }
        assert {id(leaf) for leaf in leaves} == expected_ids
