"""Node time and node amplitude as the two input variables of an exam.

Every model input that depends on the time of a node comes from one value per node,
its time from the beat start in seconds: the ``t_norm_beat`` column of ``x``, the
``delta_t`` edge attribute and ``node_rpeak_t``. Every input that depends on the
amplitude of a node comes from one value per node: the ``amplitude`` column of
``x`` and the ``delta_y`` edge attribute. The formulas are those of
:func:`explain.timeline.to_data`. The edge set, the beat spans, the R peaks and the
beat-level inputs stay as stored.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch import Tensor
from torch_geometric.data import Batch

from explain.replicate import replicate_inputs
from explain.timeline import ExamTimeline, to_data
from models.hier_model import LynxECGModel
from training.dataset import HierData
from training.inference import batch_to_forward_kwargs


@dataclass(frozen=True)
class NodeVariables:
    """One exam split into its node time, its node amplitude and the fixed rest.

    ``inputs`` are the forward kwargs of the stored exam. ``span`` is the beat span
    that divides the node time in ``t_norm_beat``, and ``r_offset`` the R-peak time
    from the beat start, both per node.
    """

    inputs: dict[str, Any]
    node_t: Tensor
    amp: Tensor
    span: Tensor
    r_offset: Tensor
    beat_of_node: Tensor
    node_features: tuple[str, ...]
    edge_attr_names: tuple[str, ...]


def node_variables(timeline: ExamTimeline) -> NodeVariables:
    item: HierData = to_data(timeline)
    fs = timeline.fs
    counts = [b.node_pos.size for b in timeline.beats]
    span = [np.float32(b.span / fs if b.span / fs > 1e-12 else 1.0) for b in timeline.beats]
    r_offset = np.array([b.r_peak / fs - b.start / fs for b in timeline.beats]).astype(np.float32)
    return NodeVariables(
        inputs=batch_to_forward_kwargs(Batch.from_data_list([item])),
        node_t=torch.from_numpy(
            np.concatenate([(b.node_pos / fs).astype(np.float32) for b in timeline.beats])
        ),
        amp=torch.from_numpy(np.concatenate([b.amp for b in timeline.beats]).astype(np.float32)),
        span=torch.from_numpy(np.repeat(np.array(span, dtype=np.float32), counts)),
        r_offset=torch.from_numpy(np.repeat(r_offset, counts)),
        beat_of_node=item.subgraph_node_batch,
        node_features=timeline.node_features,
        edge_attr_names=timeline.edge_attr_names,
    )


def model_inputs(v: NodeVariables, node_t: Tensor, amp: Tensor) -> dict[str, Any]:
    """Forward kwargs of ``node_t.shape[0] // N`` copies of the exam, copy ``k`` with
    node times ``node_t[k*N:(k+1)*N]`` and amplitudes ``amp[k*N:(k+1)*N]``."""
    n = v.node_t.shape[0]
    copies = node_t.shape[0] // n
    out = replicate_inputs(v.inputs, copies)
    span, r_offset = v.span.repeat(copies), v.r_offset.repeat(copies)
    columns = {"amplitude": amp, "t_norm_beat": node_t / span}
    out["x"] = torch.stack([columns[name] for name in v.node_features], dim=1)
    src, dst = out["edge_index"]
    deltas = {"delta_t": node_t[dst] - node_t[src], "delta_y": amp[dst] - amp[src]}
    out["edge_attr"] = torch.stack([deltas[name] for name in v.edge_attr_names], dim=1)
    out["node_rpeak_t"] = node_t - r_offset
    return out


@contextmanager
def fixed_readout_windows(model: LynxECGModel, node_rpeak_t: Tensor) -> Iterator[None]:
    """Pool the regional readout over the windows that ``node_rpeak_t`` puts each node
    in, whatever node times the forward pass gets.

    The window of a node is a step function of its time, with no gradient, so
    Integrated Gradients is complete only while the windows stay fixed.
    """
    readout = model.regional_readout
    assert readout is not None

    def hook(_module: torch.nn.Module, args: tuple) -> tuple:
        h, _, batch, num_subgraphs = args
        copies = h.shape[0] // node_rpeak_t.shape[0]
        return h, node_rpeak_t.repeat(copies), batch, num_subgraphs

    handle = readout.register_forward_pre_hook(hook)
    try:
        yield
    finally:
        handle.remove()


@dataclass(frozen=True)
class TimeAmplitudeAttribution:
    """Integrated Gradients of one logit over node time and node amplitude on one
    joint straight path. ``f_input - f_baseline`` is what the two sum to, up to
    the quadrature error; ``gradients`` counts the gradient evaluations."""

    time: Tensor
    amp: Tensor
    time_grad_x_delta: Tensor
    amp_grad_x_delta: Tensor
    f_input: float
    f_baseline: float
    quadrature_miss: float
    gradients: int


def beat_median_times(v: NodeVariables) -> Tensor:
    """Every node of a beat at the median node time of the beat."""
    t = v.node_t.numpy()
    beat = v.beat_of_node.numpy()
    medians = np.array([np.median(t[beat == s]) for s in range(int(beat.max()) + 1)])
    return torch.from_numpy(medians.astype(np.float32)[beat])


def integrated_gradients(
    model: LynxECGModel,
    v: NodeVariables,
    t_base: Tensor,
    a_base: Tensor,
    target_class: int,
    steps: int,
    micro_batch: int,
    rtol: float,
    max_gradients: int,
) -> TimeAmplitudeAttribution:
    """IG from ``(t_base, a_base)`` to the stored node times and amplitudes, with the
    readout windows of the stored node times.

    The path integral uses the midpoint rule on segments of the path. It starts from
    ``steps`` equal segments, then halves the ``micro_batch`` segments whose IG sum
    misses the logit change across them most, until the IG sum misses the logit change
    over the whole path by at most ``rtol`` of it or ``max_gradients`` gradients are
    spent. ``quadrature_miss`` is the sum of the absolute misses of the segments.
    """
    n = v.node_t.shape[0]
    dt, da = v.node_t - t_base, v.amp - a_base

    def path(alpha: Tensor) -> tuple[Tensor, Tensor]:
        a = alpha.float().view(-1, 1)
        return (t_base + a * dt).reshape(-1), (a_base + a * da).reshape(-1)

    def values(alphas: Tensor) -> Tensor:
        with torch.no_grad():
            return torch.cat(
                [
                    model(**model_inputs(v, *path(c))).logits[:, target_class].double()
                    for c in alphas.split(micro_batch)
                ]
            )

    def grads(alphas: Tensor) -> tuple[Tensor, Tensor]:
        out_t, out_a = [], []
        for c in alphas.split(micro_batch):
            t, a = (x.requires_grad_(True) for x in path(c))
            gt, ga = torch.autograd.grad(
                model(**model_inputs(v, t, a)).logits[:, target_class].sum(), (t, a)
            )
            out_t.append(gt.view(-1, n))
            out_a.append(ga.view(-1, n))
        return torch.cat(out_t), torch.cat(out_a)

    with fixed_readout_windows(model, v.inputs["node_rpeak_t"]):
        knots = torch.linspace(0.0, 1.0, steps + 1, dtype=torch.float64)
        f_knots = values(knots)
        lo, hi, f_lo, f_hi = knots[:-1], knots[1:], f_knots[:-1], f_knots[1:]
        gt, ga = grads((lo + hi) / 2)
        used = steps
        gap = float(f_knots[-1] - f_knots[0])
        while True:
            seg = (hi - lo) * ((gt * dt).sum(1) + (ga * da).sum(1)).double()
            miss = (seg - (f_hi - f_lo)).abs()
            if abs(float((seg - (f_hi - f_lo)).sum())) <= rtol * abs(gap) or used >= max_gradients:
                break
            pick = miss.topk(min(micro_batch, miss.numel())).indices
            keep = torch.ones_like(miss, dtype=torch.bool)
            keep[pick] = False
            mid = (lo[pick] + hi[pick]) / 2
            f_mid = values(mid)
            new_lo = torch.cat([lo[pick], mid])
            new_hi = torch.cat([mid, hi[pick]])
            new_gt, new_ga = grads((new_lo + new_hi) / 2)
            used += new_lo.numel()
            lo, hi = torch.cat([lo[keep], new_lo]), torch.cat([hi[keep], new_hi])
            f_lo = torch.cat([f_lo[keep], f_lo[pick], f_mid])
            f_hi = torch.cat([f_hi[keep], f_mid, f_hi[pick]])
            gt, ga = torch.cat([gt[keep], new_gt]), torch.cat([ga[keep], new_ga])
        width = (hi - lo).float().view(-1, 1)
        g1_t, g1_a = grads(torch.ones(1, dtype=torch.float64))
    return TimeAmplitudeAttribution(
        time=dt * (width * gt).sum(0),
        amp=da * (width * ga).sum(0),
        time_grad_x_delta=dt * g1_t[0],
        amp_grad_x_delta=da * g1_a[0],
        f_input=float(f_knots[-1]),
        f_baseline=float(f_knots[0]),
        quadrature_miss=float(miss.sum()),
        gradients=used,
    )
