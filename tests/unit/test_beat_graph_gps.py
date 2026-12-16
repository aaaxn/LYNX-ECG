from __future__ import annotations

import math

import numpy as np
import pytest
import torch
from pydantic import ValidationError
from torch_geometric.nn import GINEConv

from config.train_models import BeatEncoderConfig, ModelConfig
from dataset.nvg_int import build_dual_nvg_time_int_batch, build_nvg_time_int_batch
from models.beat_graph_gps import (
    BeatGraphGPS,
    _apply_continuous_rope,
    _pack_beat_topology,
    build_pairwise_beat_features,
    compute_node_geom_features,
)
from training.beat_timing import BEAT_FEATURE_NAMES


def _synthetic_batch(
    *,
    num_exams: int = 2,
    num_leads: int = 4,
    beats_per_lead: int = 3,
    nodes_per_beat: tuple[int, ...] = (20, 17, 20),
    device: str = "cpu",
    seed: int = 0,
) -> dict[str, torch.Tensor | int]:
    rng = np.random.default_rng(seed)
    xs, rpeak_ts, node_batches, edge_indices, edge_attrs = [], [], [], [], []
    subgraph_lead, subgraph_exam, beat_feats, beat_rpeak_t = [], [], [], []
    node_offset, g_idx = 0, 0
    for ex in range(num_exams):
        for lead in range(num_leads):
            for b in range(beats_per_lead):
                k = nodes_per_beat[b % len(nodes_per_beat)]
                t_u16 = np.sort(rng.choice(240, size=k, replace=False)).astype(np.uint16)
                y_i16 = rng.integers(-600, 600, size=k, dtype=np.int16)
                t_sec = t_u16.astype(np.float32) / 300.0
                span = max(float(t_sec[-1] - t_sec[0]), 1e-3)
                y_f = y_i16.astype(np.float32) / 256.0
                e_local, _ = build_dual_nvg_time_int_batch(t_u16, y_i16, np.array([0, k], np.int64))
                xs.append(np.stack([y_f, (t_sec - t_sec[0]) / span], axis=-1))
                rpeak_ts.append(t_sec - float(t_sec[k // 2]))
                node_batches.append(np.full(k, g_idx, dtype=np.int64))
                edge_indices.append(e_local.astype(np.int64) + node_offset)
                edge_attrs.append(
                    np.stack(
                        [t_sec[e_local[1]] - t_sec[e_local[0]], y_f[e_local[1]] - y_f[e_local[0]]],
                        axis=-1,
                    )
                )
                subgraph_lead.append(lead)
                subgraph_exam.append(ex)
                beat_feats.append(np.zeros(len(BEAT_FEATURE_NAMES), dtype=np.float32))
                beat_rpeak_t.append(0.8 * b + 0.4)
                node_offset += k
                g_idx += 1
    return {
        "x": torch.from_numpy(np.concatenate(xs, axis=0)).to(device),
        "edge_index": torch.from_numpy(np.concatenate(edge_indices, axis=1)).long().to(device),
        "edge_attr": torch.from_numpy(np.concatenate(edge_attrs, axis=0)).float().to(device),
        "subgraph_node_batch": torch.from_numpy(np.concatenate(node_batches)).long().to(device),
        "subgraph_lead": torch.tensor(subgraph_lead, dtype=torch.long, device=device),
        "subgraph_exam": torch.tensor(subgraph_exam, dtype=torch.long, device=device),
        "batch_size": num_exams,
        "node_rpeak_t": torch.from_numpy(np.concatenate(rpeak_ts)).float().to(device),
        "beat_feat": torch.from_numpy(np.stack(beat_feats, axis=0)).float().to(device),
        "beat_rpeak_t": torch.tensor(beat_rpeak_t, dtype=torch.float32, device=device),
        "max_lead_beats": beats_per_lead,
    }


@pytest.mark.unit
def test_compute_node_geom_features_respects_beat_boundaries_and_values() -> None:
    x = torch.tensor([[0.0, 0.0], [1.0, 0.5], [0.0, 1.0], [2.0, 0.0], [3.0, 1.0]])
    t = torch.tensor([-0.1, 0.0, 0.2, -0.05, 0.05])
    batch = torch.tensor([0, 0, 0, 1, 1])
    geom = compute_node_geom_features(x, t, batch)
    assert geom.shape == (5, 3)
    s01 = math.asinh(0.04 * 1.0 / (0.1 + 0.01))
    s12 = math.asinh(0.04 * (-1.0) / (0.2 + 0.01))
    assert geom[0, 0].item() == pytest.approx(0.0)
    assert geom[0, 1].item() == pytest.approx(s01, rel=1e-5)
    assert geom[1, 1].item() == pytest.approx(s12, rel=1e-5)
    assert geom[2, 1].item() == pytest.approx(0.0) and geom[3, 0].item() == pytest.approx(0.0)
    assert compute_node_geom_features(x[:0], t[:0], batch[:0]).shape == (0, 3)
    assert torch.equal(compute_node_geom_features(x[:1], t[:1], batch[:1]), torch.zeros(1, 3))


@pytest.mark.unit
def test_pairwise_beat_features_match_exact_dual_nvg_and_adversarial_triples() -> None:
    rng = np.random.default_rng(7)
    beats: list[tuple[np.ndarray, np.ndarray]] = [
        (np.array([117, 119, 121], np.uint16), np.array([61, -727, -1515], np.int16)),
        (np.array([0, 157, 180], np.uint16), np.array([-32768, 24339, 32705], np.int16)),
    ]
    for _ in range(15):
        k = int(rng.integers(6, 21))
        beats.append(
            (
                np.sort(rng.choice(300, size=k, replace=False)).astype(np.uint16),
                rng.integers(-2000, 2000, size=k, dtype=np.int16),
            )
        )

    s = len(beats)
    node_batches, t_all, y_all, edge_indices, edge_attrs, exact_cases = [], [], [], [], [], []
    offset = 0
    for bi, (t_u16, y_i16) in enumerate(beats):
        k = len(t_u16)
        t_sec, y_f = t_u16.astype(np.float32) / 300.0, y_i16.astype(np.float32) / 256.0
        ptr = np.array([0, k], dtype=np.int64)
        e_up, _ = build_nvg_time_int_batch(t_u16, y_i16, ptr)
        e_dual, _ = build_dual_nvg_time_int_batch(t_u16, y_i16, ptr)
        edge_indices.append(e_dual.astype(np.int64) + offset)
        edge_attrs.append(
            np.stack([t_sec[e_dual[1]] - t_sec[e_dual[0]], y_f[e_dual[1]] - y_f[e_dual[0]]], -1)
        )
        node_batches.append(np.full(k, bi, dtype=np.int64))
        t_all.append(t_sec)
        y_all.append(y_f)
        exact_cases.append((k, e_up, e_dual))
        offset += k

    batch_t = torch.from_numpy(np.concatenate(node_batches)).long()
    edge_index = torch.from_numpy(np.concatenate(edge_indices, axis=1)).long()
    edge_attr = torch.from_numpy(np.concatenate(edge_attrs, axis=0)).float()
    node_pos, max_k, valid, _keys, is_adj, is_upper, is_lower = _pack_beat_topology(
        batch_t, s, edge_index, edge_attr
    )
    t_dense = torch.zeros((s, max_k))
    y_dense = torch.zeros((s, max_k))
    t_dense[batch_t, node_pos] = torch.from_numpy(np.concatenate(t_all)).float()
    y_dense[batch_t, node_pos] = torch.from_numpy(np.concatenate(y_all)).float()

    pf = build_pairwise_beat_features(t_dense, y_dense, valid, is_adj, is_upper, is_lower)
    assert pf[0, 0, 2, 4].item() == 0.0 and pf[0, 0, 2, 5].item() == 0.0
    assert pf[1, 0, 2, 4].item() == 1.0 and pf[1, 0, 2, 5].item() == 0.0

    for bi, (k, e_up, e_dual) in enumerate(exact_cases):
        up_set = {(int(e_up[0, j]), int(e_up[1, j])) for j in range(e_up.shape[1])}
        dual_set = {(int(e_dual[0, j]), int(e_dual[1, j])) for j in range(e_dual.shape[1])}
        adj_set = {(i, i + 1) for i in range(k - 1)}
        for i in range(k):
            for j in range(i + 1, k):
                assert bool(pf[bi, i, j, 3]) == ((i, j) in adj_set)
                assert bool(pf[bi, i, j, 4]) == ((i, j) in (up_set - adj_set))
                assert bool(pf[bi, i, j, 5]) == ((i, j) in (dual_set - up_set))


@pytest.mark.unit
def test_beat_graph_gps_empty_beat_and_rope_invariance() -> None:
    torch.manual_seed(0)
    enc = BeatGraphGPS(
        in_channels=3, hidden_channels=16, mlp_hidden=32, num_layers=2, num_heads=4, dropout=0.0
    ).eval()
    x = torch.randn(5, 3)
    t = torch.tensor([-0.1, 0.0, 0.1, -0.05, 0.05])
    batch = torch.tensor([0, 0, 0, 2, 2], dtype=torch.long)
    edge_index = torch.tensor([[0, 1, 3], [1, 2, 4]], dtype=torch.long)
    edge_attr = torch.tensor([[0.1, 0.2], [0.1, -0.1], [0.1, 0.3]])
    with torch.no_grad():
        pooled, attn_maps = enc(
            x,
            edge_index,
            edge_attr,
            batch,
            num_subgraphs=3,
            node_rpeak_t=t,
            node_y=x[:, 0],
            return_attention=True,
        )
    assert pooled.shape == (3, 16) and torch.isfinite(pooled).all() and (pooled[1] == 0.0).all()
    assert attn_maps is not None and (attn_maps[0][1] == 0.0).all()

    q, k_t = torch.randn(2, 4, 8, 16), torch.randn(2, 4, 8, 16)
    times = torch.linspace(-0.3, 0.4, 8).unsqueeze(0).expand(2, 8)
    freqs = math.pi * torch.logspace(0.0, math.log10(200.0), 8)

    def scores(ts: torch.Tensor) -> torch.Tensor:
        ang = ts.unsqueeze(-1) * freqs
        qr, kr = _apply_continuous_rope(q, k_t, ang.cos().unsqueeze(1), ang.sin().unsqueeze(1))
        return qr @ kr.transpose(-2, -1)

    assert torch.allclose(scores(times), scores(times + 0.173), atol=1e-4)
    assert not torch.allclose(scores(times), scores(times * 1.5), atol=1e-2)


@pytest.mark.unit
def test_graph_gps_config_validation_and_grad() -> None:
    with pytest.raises(ValidationError, match="even"):
        ModelConfig(hidden_channels=12, axial_heads=4, beat_encoder=BeatEncoderConfig(heads=4))
    with pytest.raises(ValidationError):
        BeatEncoderConfig(layerscale_init=float("inf"))

    cfg = ModelConfig(
        hidden_channels=32,
        beat_encoder=BeatEncoderConfig(layers=2, mlp_hidden=64, heads=4, attn_dropout=0.05),
    )
    model = cfg.build(num_classes=6, num_leads=4)
    assert model.subgraph_encoder.input_proj.in_features == 6
    batch = _synthetic_batch(num_exams=2, num_leads=4, beats_per_lead=3)

    model.train()
    out_train = model(**batch)  # type: ignore[arg-type]
    out_train.logits.sum().backward()
    for name, p in model.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name

    model.eval()
    with torch.no_grad():
        out_fast = model(**batch, return_attention=False)  # type: ignore[arg-type]
        out_attn = model(**batch, return_attention=True)  # type: ignore[arg-type]
    assert torch.allclose(out_fast.logits, out_attn.logits, atol=1e-5)
    assert out_attn.attention is not None and len(out_attn.attention.intra_beat) == 2


@pytest.mark.gpu
def test_beat_graph_gps_cuda_triton_and_compile(monkeypatch: pytest.MonkeyPatch) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    import models.gine_block as gb

    triton_calls, pyg_calls = 0, 0
    orig_kernel, orig_pyg = gb.gine_block, GINEConv.forward

    def count_kernel(*args, **kwargs):
        nonlocal triton_calls
        triton_calls += 1
        return orig_kernel(*args, **kwargs)

    def count_pyg(*args, **kwargs):
        nonlocal pyg_calls
        pyg_calls += 1
        return orig_pyg(*args, **kwargs)

    monkeypatch.setattr(gb, "gine_block", count_kernel)
    monkeypatch.setattr(GINEConv, "forward", count_pyg)

    model = ModelConfig().build(num_classes=6, num_leads=12).cuda()
    batch = _synthetic_batch(num_exams=4, num_leads=12, beats_per_lead=6, device="cuda")
    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
        out = model(**batch)  # type: ignore[arg-type]
        out.logits.sum().backward()
    assert triton_calls == 3 and pyg_calls == 0 and torch.isfinite(out.logits).all()

    compiled = torch.compile(model, dynamic=True)
    model.zero_grad(set_to_none=True)
    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
        out_c = compiled(**batch)  # type: ignore[arg-type]
        out_c.logits.sum().backward()
    assert torch.isfinite(out_c.logits).all()
