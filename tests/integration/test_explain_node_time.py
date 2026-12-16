from __future__ import annotations

import h5py
import pytest
import torch
from torch_geometric.data import Batch

from explain.node_time import beat_median_times, integrated_gradients, model_inputs, node_variables
from explain.timeline import TimelineSource
from models.hier_model import LynxECGModel
from tests.fixtures.synthetic_graph_hdf5 import build_tiny_hdf5
from training.dataset import ExamGraphDataset
from training.inference import batch_to_forward_kwargs

pytestmark = pytest.mark.integration

COMBO = {
    "beat_encoder": "gine",
    "node_rpeak_time": True,
    "phase1_readout": "regional",
}


@pytest.fixture
def tiny(tmp_path):
    path = build_tiny_hdf5(tmp_path)
    with h5py.File(path, "r") as h5:
        yield path, TimelineSource(h5)


def test_node_variables_rebuild_every_stored_input(tiny) -> None:
    path, source = tiny
    dataset = ExamGraphDataset(path, exam_indices=[0, 1, 2], num_leads=2, beat_timing=True)
    for e in range(3):
        stored = batch_to_forward_kwargs(Batch.from_data_list([dataset[e]]))
        v = node_variables(source.exam(e))
        rebuilt = model_inputs(v, v.node_t, v.amp)
        assert stored.keys() == rebuilt.keys()
        for key, value in stored.items():
            if isinstance(value, torch.Tensor):
                assert torch.equal(value, rebuilt[key]), key
            else:
                assert value == rebuilt[key], key


def test_time_and_amplitude_attributions_sum_to_the_logit_change(tiny) -> None:
    _, source = tiny
    torch.manual_seed(0)
    model = LynxECGModel(num_classes=6, num_leads=2, hidden_channels=16, **COMBO).eval()
    v = node_variables(source.exam(1))
    t_base, a_base = beat_median_times(v), torch.zeros_like(v.amp)
    ig = integrated_gradients(
        model, v, t_base, a_base, 2, steps=16, micro_batch=8, rtol=0.01, max_gradients=4096
    )
    gap = ig.f_input - ig.f_baseline
    assert abs(float(ig.time.sum() + ig.amp.sum()) - gap) <= 0.011 * abs(gap)
    assert float(ig.time.abs().sum()) > 0 and float(ig.amp.abs().sum()) > 0
