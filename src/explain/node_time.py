"""Joint node-time and node-amplitude Integrated Gradients for LYNX v3."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch import Tensor
from torch_geometric.data import Batch

from explain.ecg_taxonomy import REGION_ORDER
from explain.region_intervention import RegionNodeMasks
from explain.replicate import replicate_inputs
from explain.timeline import ExamTimeline, to_data
from models.hier_model import LynxECGModel
from training.dataset import HierData
from training.inference import batch_to_forward_kwargs


@dataclass(frozen=True)
class NodeVariables:
    """One exam split into its differentiable node times, node amplitudes, and fixed context."""

    inputs: dict[str, Any]
    node_t: Tensor
    amp: Tensor
    span: Tensor
    r_offset: Tensor
    beat_of_node: Tensor
    node_features: tuple[str, ...]
    edge_attr_names: tuple[str, ...]
    edge_attributes: str = "derived"

    def to(self, device: torch.device | str) -> NodeVariables:
        dev = torch.device(device)
        moved_inputs = {
            k: v.to(dev) if isinstance(v, Tensor) else v for k, v in self.inputs.items()
        }
        return NodeVariables(
            inputs=moved_inputs,
            node_t=self.node_t.to(dev),
            amp=self.amp.to(dev),
            span=self.span.to(dev),
            r_offset=self.r_offset.to(dev),
            beat_of_node=self.beat_of_node.to(dev),
            node_features=self.node_features,
            edge_attr_names=self.edge_attr_names,
            edge_attributes=self.edge_attributes,
        )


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
        edge_attributes=timeline.representation.edge_attributes,
    )


def model_inputs(v: NodeVariables, node_t: Tensor, amp: Tensor) -> dict[str, Any]:
    n = v.node_t.shape[0]
    copies = node_t.shape[0] // n
    out = replicate_inputs(v.inputs, copies)
    span, r_offset = v.span.repeat(copies), v.r_offset.repeat(copies)
    columns = {"amplitude": amp, "t_norm_beat": node_t / span}
    if "dt_consecutive" in v.node_features:
        t2d = node_t.view(copies, n)
        same_beat = v.beat_of_node[:-1] == v.beat_of_node[1:]
        dt_fwd = torch.zeros_like(t2d)
        dt_fwd[:, :-1] = torch.where(same_beat[None, :], t2d[:, 1:] - t2d[:, :-1], 0.0)
        columns["dt_consecutive"] = dt_fwd.reshape(-1)
    out["x"] = torch.stack([columns[name] for name in v.node_features], dim=1)
    if v.edge_attributes == "zero":
        out["edge_attr"] = torch.zeros_like(out["edge_attr"])
    else:
        src, dst = out["edge_index"]
        deltas = {"delta_t": node_t[dst] - node_t[src], "delta_y": amp[dst] - amp[src]}
        out["edge_attr"] = torch.stack([deltas[name] for name in v.edge_attr_names], dim=1)
    out["node_rpeak_t"] = node_t - r_offset
    return out


@contextmanager
def fixed_readout_windows(
    model: LynxECGModel,
    node_rpeak_t: Tensor,
    *,
    edge_attr: Tensor | None = None,
    num_subgraphs: int | None = None,
) -> Iterator[None]:
    """Freeze discrete step functions (regional readout windows and Dual-NVG view codes)."""
    readout = model.regional_readout
    enc = model.subgraph_encoder

    def hook(_module: torch.nn.Module, args: tuple) -> tuple:
        h, _, batch, n_sub = args
        copies = h.shape[0] // node_rpeak_t.shape[0]
        return h, node_rpeak_t.repeat(copies), batch, n_sub

    handle = readout.register_forward_pre_hook(hook)
    prev_attr = enc._frozen_codes_edge_attr
    prev_sub = enc._frozen_codes_subgraphs
    if edge_attr is not None and num_subgraphs is not None:
        enc._frozen_codes_edge_attr = edge_attr.detach()
        enc._frozen_codes_subgraphs = num_subgraphs
    try:
        yield
    finally:
        handle.remove()
        enc._frozen_codes_edge_attr = prev_attr
        enc._frozen_codes_subgraphs = prev_sub


@dataclass(frozen=True)
class TimeAmplitudeAttribution:
    """Adaptive midpoint Integrated Gradients over node time and node amplitude."""

    time: Tensor
    amp: Tensor
    time_grad_x_delta: Tensor
    amp_grad_x_delta: Tensor
    f_input: float
    f_baseline: float
    quadrature_miss: float
    gradients: int


def _beat_medians(v: NodeVariables) -> np.ndarray:
    t = v.node_t.detach().float().cpu().numpy()
    beat = v.beat_of_node.detach().cpu().numpy()
    medians = np.array([np.median(t[beat == s]) for s in range(int(beat.max()) + 1)])
    return medians[beat]


def beat_median_times(v: NodeVariables) -> Tensor:
    """Collapse every node of a beat onto the beat's median node time."""
    return torch.from_numpy(_beat_medians(v).astype(np.float32)).to(v.node_t.device)


def contracted_beat_times(v: NodeVariables, *, scale: float = 0.1) -> Tensor:
    """Contract each beat's node times towards its median: ``t_med + scale * (t - t_med)``.

    Unlike :func:`beat_median_times`, consecutive node gaps shrink by ``scale``
    instead of vanishing, preserving strict within-beat time ordering.
    """
    if not 0.0 < scale <= 1.0:
        raise ValueError(f"scale must be in (0, 1], got {scale}")
    t = v.node_t.detach().float().cpu().numpy().astype(np.float64)
    med = _beat_medians(v)
    out = med + scale * (t - med)
    return torch.from_numpy(out.astype(np.float32)).to(v.node_t.device)


def integrated_gradients(
    model: LynxECGModel,
    v: NodeVariables,
    t_base: Tensor,
    a_base: Tensor,
    target_class: int,
    steps: int = 32,
    micro_batch: int = 16,
    rtol: float = 1e-2,
    max_gradients: int = 256,
) -> TimeAmplitudeAttribution:
    """Adaptive midpoint IG from ``(t_base, a_base)`` to stored ``(v.node_t, v.amp)``.

    ``max_gradients`` bounds every gradient evaluation, including the final
    ``g1`` at the input used for ``*_grad_x_delta``; ``gradients`` reports the
    total actually spent (always ``<= max_gradients``).
    """
    if steps < 1:
        raise ValueError(f"steps must be >= 1, got {steps}")
    if max_gradients < steps + 1:
        raise ValueError(
            f"max_gradients={max_gradients} cannot cover {steps} midpoints plus the final gradient"
        )
    device = v.node_t.device
    t_base = t_base.to(device)
    a_base = a_base.to(device)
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

    was_training = model.training
    model.eval()
    try:
        with fixed_readout_windows(
            model,
            v.inputs["node_rpeak_t"],
            edge_attr=v.inputs["edge_attr"],
            num_subgraphs=int(v.inputs["subgraph_lead"].shape[0]),
        ):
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
                pick = miss.topk(min(micro_batch, miss.numel(), budget)).indices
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
            used += 1
    finally:
        model.train(was_training)

    return TimeAmplitudeAttribution(
        time=(dt * (width * gt).sum(0)).detach(),
        amp=(da * (width * ga).sum(0)).detach(),
        time_grad_x_delta=(dt * g1_t[0]).detach(),
        amp_grad_x_delta=(da * g1_a[0]).detach(),
        f_input=float(f_knots[-1]),
        f_baseline=float(f_knots[0]),
        quadrature_miss=float(miss.sum()),
        gradients=used,
    )


def regional_time_amp_summary(
    attr: TimeAmplitudeAttribution, masks: RegionNodeMasks
) -> dict[str, dict[str, float]]:
    """Aggregate time and amplitude attributions inside the PR, QRS, and T node masks.

    Per region: signed sums (``time_sum``, ``amp_sum``), absolute mass
    (``time_abs``, ``amp_abs``), the share of the exam's absolute mass
    (``*_share``, ``nan`` when the exam's mass is zero), and the lift of that
    share over the region's node share (``*_lift``, ``nan`` for an empty region
    or zero mass), matching :func:`explain.clinical_alignment.region_alignment`.
    """
    time, amp = attr.time.detach(), attr.amp.detach()
    if masks.pr.shape != time.shape or amp.shape != time.shape:
        raise ValueError(
            f"masks {tuple(masks.pr.shape)} must match attributions {tuple(time.shape)}"
        )
    n_nodes = time.numel()
    totals = {"time": float(time.abs().sum()), "amp": float(amp.abs().sum())}
    out: dict[str, dict[str, float]] = {}
    for region in REGION_ORDER:
        mask = getattr(masks, region).to(time.device)
        n_region = int(mask.sum())
        node_share = n_region / n_nodes if n_nodes else float("nan")
        row: dict[str, float] = {}
        for name, values in (("time", time), ("amp", amp)):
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
