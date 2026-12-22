"""Joint Integrated Gradients over node times and node amplitudes."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch import Tensor

from lynx_ecg.explain.attribution import MICRO_BATCH, frozen_view_codes, replicate_inputs
from lynx_ecg.explain.regions import REGION_ORDER
from lynx_ecg.explain.timeline import ExamTimeline, exam_inputs
from lynx_ecg.model.lynx import LynxECGModel


@dataclass(frozen=True)
class NodeVariables:
    """One exam split into node times, node amplitudes and the fixed rest of its inputs."""

    inputs: dict[str, Any]
    node_t: Tensor
    amp: Tensor
    span: Tensor
    r_offset: Tensor
    timeline: ExamTimeline


def node_variables(timeline: ExamTimeline, device: torch.device | str = "cpu") -> NodeVariables:
    fs, beats = timeline.fs, timeline.beats
    counts = [b.node_pos.size for b in beats]
    span = np.array([b.span / fs if b.span / fs > 1e-12 else 1.0 for b in beats], np.float32)
    r_offset = np.array([b.r_peak / fs - b.start / fs for b in beats]).astype(np.float32)

    def tensor(values: np.ndarray) -> Tensor:
        return torch.from_numpy(values).to(device)

    return NodeVariables(
        inputs=exam_inputs(timeline, device),
        node_t=tensor(np.concatenate([(b.node_pos / fs).astype(np.float32) for b in beats])),
        amp=tensor(np.concatenate([b.amp for b in beats]).astype(np.float32)),
        span=tensor(np.repeat(span, counts)),
        r_offset=tensor(np.repeat(r_offset, counts)),
        timeline=timeline,
    )


def model_inputs(v: NodeVariables, node_t: Tensor, amp: Tensor) -> dict[str, Any]:
    """Model inputs as a differentiable function of one or more copies of times and amplitudes."""
    n = v.node_t.shape[0]
    copies = node_t.shape[0] // n
    out = replicate_inputs(v.inputs, copies)
    span, r_offset = v.span.repeat(copies), v.r_offset.repeat(copies)
    columns = {"amplitude": amp, "t_norm_beat": node_t / span}
    if "dt_consecutive" in v.timeline.node_features:
        times = node_t.view(copies, n)
        beat = v.inputs["subgraph_node_batch"]
        forward = torch.zeros_like(times)
        forward[:, :-1] = torch.where(beat[:-1] == beat[1:], times[:, 1:] - times[:, :-1], 0.0)
        columns["dt_consecutive"] = forward.reshape(-1)
    out["x"] = torch.stack([columns[name] for name in v.timeline.node_features], dim=1)
    if v.timeline.representation.edge_attributes == "zero":
        out["edge_attr"] = torch.zeros_like(out["edge_attr"])
    else:
        src, dst = out["edge_index"]
        deltas = {"delta_t": node_t[dst] - node_t[src], "delta_y": amp[dst] - amp[src]}
        out["edge_attr"] = torch.stack([deltas[name] for name in v.timeline.edge_attr_names], dim=1)
    out["node_rpeak_t"] = node_t - r_offset
    return out


@contextmanager
def fixed_readout_windows(model: LynxECGModel, node_rpeak_t: Tensor) -> Iterator[None]:
    """Keep each node in its regional readout window while its time moves."""

    def hook(_module: torch.nn.Module, args: tuple) -> tuple:
        h, _, batch, n_sub = args
        return h, node_rpeak_t.repeat(h.shape[0] // node_rpeak_t.shape[0]), batch, n_sub

    handle = model.regional_readout.register_forward_pre_hook(hook)
    try:
        yield
    finally:
        handle.remove()


def baseline_times(v: NodeVariables, kind: str) -> Tensor:
    """Node times of the IG baseline, built around each beat's median node time.

    ``median`` puts every node on it; ``contracted`` shrinks each beat towards it by 10x, which
    keeps the order of the nodes.
    """
    t = v.node_t.detach().cpu().numpy()
    beat = v.inputs["subgraph_node_batch"].cpu().numpy()
    medians = np.array([np.median(t[beat == s]) for s in range(int(beat.max()) + 1)])[beat]
    if kind == "contracted":
        medians = medians + 0.1 * (t.astype(np.float64) - medians)
    return torch.from_numpy(medians.astype(np.float32)).to(v.node_t.device)


@dataclass(frozen=True)
class TimeAmplitudeAttribution:
    """Per-node IG of time and amplitude, with the integration diagnostics."""

    time: Tensor
    amp: Tensor
    time_grad_x_delta: Tensor
    amp_grad_x_delta: Tensor
    f_input: float
    f_baseline: float
    quadrature_miss: float
    gradients: int


def time_amp_integrated_gradients(
    model: LynxECGModel,
    v: NodeVariables,
    t_base: Tensor,
    a_base: Tensor,
    target_class: int,
    steps: int = 32,
    rtol: float = 1e-2,
) -> TimeAmplitudeAttribution:
    """Adaptive midpoint IG from ``(t_base, a_base)`` to the stored times and amplitudes.

    Intervals that miss the measured logit change the most are halved until the total is within
    ``rtol`` or the gradient budget, ``max(8 * steps, 256)``, is spent.
    """
    max_gradients = max(steps * 8, 256)
    device = v.node_t.device
    n = v.node_t.shape[0]
    dt, da = v.node_t - t_base, v.amp - a_base

    def path(alpha: Tensor) -> tuple[Tensor, Tensor]:
        a = alpha.to(device=device, dtype=torch.float32).view(-1, 1)
        return (t_base + a * dt).reshape(-1), (a_base + a * da).reshape(-1)

    def values(alphas: Tensor) -> Tensor:
        with torch.no_grad():
            return torch.cat(
                [
                    model(**model_inputs(v, *path(c))).logits[:, target_class].double()
                    for c in alphas.split(MICRO_BATCH)
                ]
            )

    def grads(alphas: Tensor) -> tuple[Tensor, Tensor]:
        out_t, out_a = [], []
        for c in alphas.split(MICRO_BATCH):
            t, a = (x.requires_grad_(True) for x in path(c))
            logits = model(**model_inputs(v, t, a)).logits
            gt, ga = torch.autograd.grad(logits[:, target_class].sum(), (t, a))
            out_t.append(gt.view(-1, n))
            out_a.append(ga.view(-1, n))
        return torch.cat(out_t), torch.cat(out_a)

    with fixed_readout_windows(model, v.inputs["node_rpeak_t"]), frozen_view_codes(model, v.inputs):
        knots = torch.linspace(0.0, 1.0, steps + 1, dtype=torch.float64, device=device)
        f_knots = values(knots)
        lo, hi, f_lo, f_hi = knots[:-1], knots[1:], f_knots[:-1], f_knots[1:]
        gt, ga = grads((lo + hi) / 2)
        used = steps
        gap = float(f_knots[-1] - f_knots[0])
        while True:
            seg = (hi - lo) * ((gt * dt).sum(1) + (ga * da).sum(1)).double()
            miss = (seg - (f_hi - f_lo)).abs()
            budget = (max_gradients - 1 - used) // 2
            if abs(float((seg - (f_hi - f_lo)).sum())) <= rtol * abs(gap) or budget < 1:
                break
            pick = miss.topk(min(MICRO_BATCH, miss.numel(), budget)).indices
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
        g1_t, g1_a = grads(torch.ones(1, dtype=torch.float64, device=device))

    return TimeAmplitudeAttribution(
        time=(dt * (width * gt).sum(0)).detach(),
        amp=(da * (width * ga).sum(0)).detach(),
        time_grad_x_delta=(dt * g1_t[0]).detach(),
        amp_grad_x_delta=(da * g1_a[0]).detach(),
        f_input=float(f_knots[-1]),
        f_baseline=float(f_knots[0]),
        quadrature_miss=float(miss.sum()),
        gradients=used + 1,
    )


def regional_time_amp_summary(
    attr: TimeAmplitudeAttribution, masks: dict[str, Tensor]
) -> dict[str, dict[str, float]]:
    """Signed sum, absolute mass, share of the exam's mass and lift, per region."""
    totals = {"time": float(attr.time.abs().sum()), "amp": float(attr.amp.abs().sum())}
    out: dict[str, dict[str, float]] = {}
    for region in REGION_ORDER:
        mask = masks[region].to(attr.time.device)
        n_region = int(mask.sum())
        node_share = n_region / attr.time.numel()
        row: dict[str, float] = {}
        for name, values in (("time", attr.time), ("amp", attr.amp)):
            inside = values[mask]
            abs_mass = float(inside.abs().sum())
            share = abs_mass / totals[name] if totals[name] > 0 else float("nan")
            row[f"{name}_sum"] = float(inside.sum())
            row[f"{name}_abs"] = abs_mass
            row[f"{name}_share"] = share
            row[f"{name}_lift"] = (
                share / node_share if n_region and totals[name] > 0 else float("nan")
            )
        out[region] = row
    return out
