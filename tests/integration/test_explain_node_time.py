from __future__ import annotations

import math

import h5py
import numpy as np
import pytest
import torch
from torch_geometric.data import Batch

from explain.node_time import (
    TimeAmplitudeAttribution,
    beat_median_times,
    contracted_beat_times,
    integrated_gradients,
    model_inputs,
    node_variables,
    regional_time_amp_summary,
)
from explain.region_intervention import RegionNodeMasks
from explain.timeline import TimelineSource
from models.hier_model import LynxECGModel
from tests.fixtures.synthetic_graph_hdf5 import build_tiny_hdf5
from training.dataset import ExamGraphDataset
from training.inference import batch_to_forward_kwargs

pytestmark = pytest.mark.integration


@pytest.fixture
def tiny(tmp_path):
    path = build_tiny_hdf5(tmp_path)
    with h5py.File(path, "r") as h5:
        yield path, TimelineSource(h5)


def test_node_variables_rebuild_every_stored_input(tiny) -> None:
    path, source = tiny
    dataset = ExamGraphDataset(path, exam_indices=[0, 1, 2], num_leads=2)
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
    model = LynxECGModel(
        num_classes=6,
        num_leads=2,
        hidden_channels=16,
        beat_encoder_layers=1,
        beat_encoder_heads=2,
        axial_heads=2,
    ).eval()
    v = node_variables(source.exam(1))
    t_base, a_base = beat_median_times(v), torch.zeros_like(v.amp)
    ig = integrated_gradients(
        model, v, t_base, a_base, 2, steps=16, micro_batch=8, rtol=0.01, max_gradients=4096
    )
    gap = ig.f_input - ig.f_baseline
    assert abs(float(ig.time.sum() + ig.amp.sum()) - gap) <= 0.011 * abs(gap)
    assert float(ig.time.abs().sum()) > 0 and float(ig.amp.abs().sum()) > 0


def _model() -> LynxECGModel:
    torch.manual_seed(0)
    return LynxECGModel(
        num_classes=6,
        num_leads=2,
        hidden_channels=16,
        beat_encoder_layers=1,
        beat_encoder_heads=2,
        axial_heads=2,
    ).eval()


def test_contracted_beat_times_keep_order_and_median(tiny) -> None:
    _, source = tiny
    v = node_variables(source.exam(0))
    collapsed = beat_median_times(v)
    contracted = contracted_beat_times(v, scale=0.1)
    assert contracted.dtype == torch.float32 and contracted.shape == v.node_t.shape
    torch.testing.assert_close(contracted_beat_times(v, scale=1.0), v.node_t)
    beat = v.beat_of_node
    same = beat[1:] == beat[:-1]
    gaps = (contracted[1:] - contracted[:-1])[same]
    orig_gaps = (v.node_t[1:] - v.node_t[:-1])[same]
    assert bool((gaps > 0).all())
    torch.testing.assert_close(gaps, 0.1 * orig_gaps, rtol=1e-3, atol=1e-6)
    assert bool(((collapsed[1:] - collapsed[:-1])[same] == 0).all())
    for s in range(int(beat.max()) + 1):
        m = beat == s
        assert float(np.median(contracted[m].numpy())) == pytest.approx(
            float(np.median(v.node_t[m].numpy())), abs=1e-6
        )
    for bad in (0.0, -0.1, 1.5):
        with pytest.raises(ValueError, match="scale"):
            contracted_beat_times(v, scale=bad)


def test_contracted_baseline_attributions_are_complete(tiny) -> None:
    _, source = tiny
    model = _model()
    v = node_variables(source.exam(1))
    t_base, a_base = contracted_beat_times(v), torch.zeros_like(v.amp)
    ig = integrated_gradients(
        model, v, t_base, a_base, 2, steps=16, micro_batch=8, rtol=0.01, max_gradients=4096
    )
    gap = ig.f_input - ig.f_baseline
    assert abs(float(ig.time.sum() + ig.amp.sum()) - gap) <= 0.011 * abs(gap)
    assert ig.gradients <= 4096


def _count_gradient_rows(model: LynxECGModel) -> tuple[list[int], object]:
    rows: list[int] = []

    def hook(_module, _args, output) -> None:
        if torch.is_grad_enabled():
            rows.append(int(output.logits.shape[0]))

    return rows, model.register_forward_hook(hook)


@pytest.mark.parametrize(("steps", "max_gradients"), [(4, 5), (4, 9), (4, 10), (8, 40)])
def test_gradient_budget_is_never_exceeded_and_counts_the_final_gradient(
    tiny, steps: int, max_gradients: int
) -> None:
    _, source = tiny
    model = _model()
    v = node_variables(source.exam(1))
    rows, handle = _count_gradient_rows(model)
    try:
        ig = integrated_gradients(
            model,
            v,
            beat_median_times(v),
            torch.zeros_like(v.amp),
            2,
            steps=steps,
            micro_batch=8,
            rtol=0.0,
            max_gradients=max_gradients,
        )
    finally:
        handle.remove()
    assert sum(rows) == ig.gradients <= max_gradients
    assert ig.gradients >= max_gradients - 1


def test_gradient_budget_must_cover_midpoints_and_final_gradient(tiny) -> None:
    _, source = tiny
    v = node_variables(source.exam(1))
    with pytest.raises(ValueError, match="max_gradients"):
        integrated_gradients(
            _model(), v, beat_median_times(v), torch.zeros_like(v.amp), 2, steps=8,
            max_gradients=8,
        )  # fmt: skip


def test_regional_time_amp_summary_aggregates_disjoint_regions() -> None:
    time = torch.tensor([1.0, -2.0, 3.0, 0.0, -4.0, 0.0])
    amp = torch.tensor([0.0, 1.0, 1.0, -1.0, 0.0, 1.0])
    attr = TimeAmplitudeAttribution(
        time=time,
        amp=amp,
        time_grad_x_delta=time,
        amp_grad_x_delta=amp,
        f_input=0.0,
        f_baseline=0.0,
        quadrature_miss=0.0,
        gradients=0,
    )
    masks = RegionNodeMasks(
        pr=torch.tensor([True, True, False, False, False, False]),
        qrs=torch.tensor([False, False, True, False, False, False]),
        t=torch.zeros(6, dtype=torch.bool),
    )
    out = regional_time_amp_summary(attr, masks)
    assert set(out) == {"pr", "qrs", "t"}
    pr, qrs, t = out["pr"], out["qrs"], out["t"]
    assert pr["time_sum"] == -1.0 and pr["time_abs"] == 3.0 and pr["amp_sum"] == 1.0
    assert pr["time_share"] == pytest.approx(3.0 / 10.0)
    assert pr["time_lift"] == pytest.approx((3.0 / 10.0) / (2 / 6))
    assert pr["amp_share"] == pytest.approx(1.0 / 4.0)
    assert qrs["time_abs"] == 3.0 and qrs["amp_lift"] == pytest.approx((1 / 4) / (1 / 6))
    assert t["time_sum"] == 0.0 and t["time_abs"] == 0.0
    assert math.isnan(t["time_lift"]) and math.isnan(t["amp_lift"])
    assert set(pr) == {
        "time_abs", "amp_abs", "time_share", "amp_share",
        "time_lift", "amp_lift", "time_sum", "amp_sum",
    }  # fmt: skip

    zero = TimeAmplitudeAttribution(torch.zeros(6), amp, torch.zeros(6), amp, 0.0, 0.0, 0.0, 0)
    assert math.isnan(regional_time_amp_summary(zero, masks)["pr"]["time_share"])
    with pytest.raises(ValueError, match="must match"):
        regional_time_amp_summary(
            attr,
            RegionNodeMasks(
                pr=torch.zeros(5, dtype=torch.bool),
                qrs=torch.zeros(5, dtype=torch.bool),
                t=torch.zeros(5, dtype=torch.bool),
            ),
        )
