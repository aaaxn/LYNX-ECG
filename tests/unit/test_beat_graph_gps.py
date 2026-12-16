from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch
from pydantic import ValidationError
from torch_geometric.nn import GINEConv

from config.train_models import BeatEncoderConfig, GraphGpsBeatEncoderConfig, ModelConfig
from dataset.nvg_int import build_dual_nvg_time_int_batch, build_nvg_time_int_batch
from models.beat_graph_gps import (
    BeatGraphGPS,
    _apply_continuous_rope,
    _pack_beat_topology,
    build_pairwise_beat_features,
    compute_node_geom_features,
)
from training.beat_timing import BEAT_FEATURE_NAMES
from training.checkpoint import reconstruct_model_from_ckpt, save_checkpoint
from training.hdf5_meta import DatasetFingerprint
from training.splits import SplitRecord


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
    xs = []
    rpeak_ts = []
    node_batches = []
    edge_indices = []
    edge_attrs = []
    subgraph_lead = []
    subgraph_exam = []
    subgraph_beat = []
    beat_feats = []
    beat_rpeak_t = []

    node_offset = 0
    g_idx = 0
    for ex in range(num_exams):
        for lead in range(num_leads):
            for b in range(beats_per_lead):
                k = nodes_per_beat[b % len(nodes_per_beat)]
                t_u16 = np.sort(rng.choice(240, size=k, replace=False)).astype(np.uint16)
                y_i16 = rng.integers(-600, 600, size=k, dtype=np.int16)
                t_sec = t_u16.astype(np.float32) / 300.0
                span = max(float(t_sec[-1] - t_sec[0]), 1e-3)
                t_norm = (t_sec - t_sec[0]) / span
                y_f = y_i16.astype(np.float32) / 256.0
                r_sec = float(t_sec[k // 2])
                t_rel = t_sec - r_sec

                ptr = np.array([0, k], dtype=np.int64)
                e_local, _ = build_dual_nvg_time_int_batch(t_u16, y_i16, ptr)
                e_global = e_local.astype(np.int64) + node_offset
                dt = t_sec[e_local[1]] - t_sec[e_local[0]]
                dy = y_f[e_local[1]] - y_f[e_local[0]]

                xs.append(np.stack([y_f, t_norm], axis=-1))
                rpeak_ts.append(t_rel)
                node_batches.append(np.full(k, g_idx, dtype=np.int64))
                edge_indices.append(e_global)
                edge_attrs.append(np.stack([dt, dy], axis=-1))
                subgraph_lead.append(lead)
                subgraph_exam.append(ex)
                subgraph_beat.append(b)
                beat_feats.append(np.zeros(len(BEAT_FEATURE_NAMES), dtype=np.float32))
                beat_rpeak_t.append(0.8 * b + 0.4)
                node_offset += k
                g_idx += 1

    return {
        "x": torch.from_numpy(np.concatenate(xs, axis=0)).to(device),
        "edge_index": torch.from_numpy(np.concatenate(edge_indices, axis=1)).long().to(device),
        "edge_attr": torch.from_numpy(np.concatenate(edge_attrs, axis=0)).float().to(device),
        "subgraph_node_batch": torch.from_numpy(np.concatenate(node_batches)).long().to(device),
        "super_edge_index": torch.empty((2, 0), dtype=torch.long, device=device),
        "super_edge_step": torch.empty((0,), dtype=torch.long, device=device),
        "subgraph_lead": torch.tensor(subgraph_lead, dtype=torch.long, device=device),
        "subgraph_exam": torch.tensor(subgraph_exam, dtype=torch.long, device=device),
        "subgraph_beat": torch.tensor(subgraph_beat, dtype=torch.long, device=device),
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
    assert geom[0, 2].item() == pytest.approx(math.log1p(0.1 * 100.0), rel=1e-5)

    assert geom[1, 0].item() == pytest.approx(s01, rel=1e-5)
    assert geom[1, 1].item() == pytest.approx(s12, rel=1e-5)
    assert geom[1, 2].item() == pytest.approx(math.log1p(0.15 * 100.0), rel=1e-5)

    assert geom[2, 1].item() == pytest.approx(0.0)
    assert geom[3, 0].item() == pytest.approx(0.0)
    assert geom[3, 1].item() == pytest.approx(s01, rel=1e-5)

    assert compute_node_geom_features(x[:0], t[:0], batch[:0]).shape == (0, 3)
    assert torch.equal(compute_node_geom_features(x[:1], t[:1], batch[:1]), torch.zeros(1, 3))


@pytest.mark.unit
def test_pairwise_beat_features_match_exact_dual_nvg_and_adversarial_triples() -> None:
    rng = np.random.default_rng(7)
    beats: list[tuple[np.ndarray, np.ndarray]] = [
        (np.array([117, 119, 121], dtype=np.uint16), np.array([61, -727, -1515], dtype=np.int16)),
        (
            np.array([0, 157, 180], dtype=np.uint16),
            np.array([-32768, 24339, 32705], dtype=np.int16),
        ),
    ]
    for _ in range(20):
        k = int(rng.integers(6, 21))
        t_u16 = np.sort(rng.choice(300, size=k, replace=False)).astype(np.uint16)
        y_i16 = rng.integers(-2000, 2000, size=k, dtype=np.int16)
        beats.append((t_u16, y_i16))

    s = len(beats)
    node_batches = []
    t_all = []
    y_all = []
    edge_indices = []
    edge_attrs = []
    exact_cases = []
    offset = 0
    for bi, (t_u16, y_i16) in enumerate(beats):
        k = len(t_u16)
        t_sec = t_u16.astype(np.float32) / 300.0
        y_f = y_i16.astype(np.float32) / 256.0
        ptr = np.array([0, k], dtype=np.int64)
        e_up, _ = build_nvg_time_int_batch(t_u16, y_i16, ptr)
        e_dual, _ = build_dual_nvg_time_int_batch(t_u16, y_i16, ptr)
        dt = t_sec[e_dual[1]] - t_sec[e_dual[0]]
        dy = y_f[e_dual[1]] - y_f[e_dual[0]]
        edge_indices.append(e_dual.astype(np.int64) + offset)
        edge_attrs.append(np.stack([dt, dy], axis=-1))
        node_batches.append(np.full(k, bi, dtype=np.int64))
        t_all.append(t_sec)
        y_all.append(y_f)
        exact_cases.append((k, e_up, e_dual))
        offset += k

    batch_t = torch.from_numpy(np.concatenate(node_batches)).long()
    edge_index = torch.from_numpy(np.concatenate(edge_indices, axis=1)).long()
    edge_attr = torch.from_numpy(np.concatenate(edge_attrs, axis=0)).float()
    t_flat = torch.from_numpy(np.concatenate(t_all)).float()
    y_flat = torch.from_numpy(np.concatenate(y_all)).float()

    node_pos, max_k, valid, _keys, is_adj, is_upper, is_lower = _pack_beat_topology(
        batch_t, s, edge_index, edge_attr
    )
    t_dense = torch.zeros((s, max_k), dtype=torch.float32)
    y_dense = torch.zeros((s, max_k), dtype=torch.float32)
    t_dense[batch_t, node_pos] = t_flat
    y_dense[batch_t, node_pos] = y_flat

    pf = build_pairwise_beat_features(t_dense, y_dense, valid, is_adj, is_upper, is_lower)
    assert pf.shape == (s, max_k, max_k, 6)

    assert pf[0, 0, 2, 4].item() == 0.0 and pf[0, 0, 2, 5].item() == 0.0
    assert pf[1, 0, 2, 4].item() == 1.0 and pf[1, 0, 2, 5].item() == 0.0

    for bi, (k, e_up, e_dual) in enumerate(exact_cases):
        up_set = {(int(e_up[0, j]), int(e_up[1, j])) for j in range(e_up.shape[1])}
        dual_set = {(int(e_dual[0, j]), int(e_dual[1, j])) for j in range(e_dual.shape[1])}
        adj_set = {(i, i + 1) for i in range(k - 1)}
        exp_up = up_set - adj_set
        exp_lo = dual_set - up_set

        got_adj = pf[bi, :k, :k, 3]
        got_up = pf[bi, :k, :k, 4]
        got_lo = pf[bi, :k, :k, 5]

        for i in range(k):
            for j in range(i + 1, k):
                assert bool(got_adj[i, j]) == ((i, j) in adj_set)
                assert bool(got_adj[j, i]) == ((i, j) in adj_set)
                assert bool(got_up[i, j]) == ((i, j) in exp_up)
                assert bool(got_up[j, i]) == ((i, j) in exp_up)
                assert bool(got_lo[i, j]) == ((i, j) in exp_lo)
                assert bool(got_lo[j, i]) == ((i, j) in exp_lo)

        if k < max_k:
            assert (pf[bi, k:, :, :] == 0).all()
            assert (pf[bi, :, k:, :] == 0).all()

    sym_edge_index = torch.cat([edge_index, edge_index.flip(0)], dim=1)
    sym_edge_attr = torch.cat([edge_attr, -edge_attr], dim=0)
    _, _, _, _, sym_adj, sym_up, sym_lo = _pack_beat_topology(
        batch_t, s, sym_edge_index, sym_edge_attr
    )
    assert torch.equal(sym_adj, is_adj)
    assert torch.equal(sym_up, is_upper)
    assert torch.equal(sym_lo, is_lower)

    _, _, _, _, z_adj, z_up, z_lo = _pack_beat_topology(
        batch_t,
        s,
        torch.empty((2, 0), dtype=torch.long),
        torch.empty((0, 2), dtype=torch.float32),
    )
    assert (z_adj == 0).all() and (z_up == 0).all() and (z_lo == 0).all()


@pytest.mark.unit
def test_beat_graph_gps_empty_beat_attention_is_zero_and_finite() -> None:
    torch.manual_seed(0)
    enc = BeatGraphGPS(
        in_channels=3, hidden_channels=16, mlp_hidden=32, num_layers=2, num_heads=4, dropout=0.0
    )
    enc.eval()
    x = torch.randn(5, 3)
    t = torch.tensor([-0.1, 0.0, 0.1, -0.05, 0.05])
    y = x[:, 0]
    batch = torch.tensor([0, 0, 0, 2, 2], dtype=torch.long)
    edge_index = torch.tensor([[0, 1, 3], [1, 2, 4]], dtype=torch.long)
    edge_attr = torch.tensor([[0.1, 0.2], [0.1, -0.1], [0.1, 0.3]], dtype=torch.float32)

    with torch.no_grad():
        pooled, attn_maps = enc(
            x,
            edge_index,
            edge_attr,
            batch,
            num_subgraphs=3,
            node_rpeak_t=t,
            node_y=y,
            return_attention=True,
        )
    assert pooled.shape == (3, 16)
    assert torch.isfinite(pooled).all()
    assert (pooled[1] == 0.0).all()
    assert attn_maps is not None and len(attn_maps) == 2
    for w in attn_maps:
        assert w.shape == (3, 4, 3, 3)
        assert torch.isfinite(w).all()
        assert (w[1] == 0.0).all()
        assert (w[2, :, 2:, :] == 0.0).all()
        assert (w[2, :, :2, 2:] == 0.0).all()


@pytest.mark.unit
def test_continuous_time_rope_depends_only_on_relative_time_difference() -> None:
    torch.manual_seed(0)
    s, h, k, d = 2, 4, 8, 16
    q = torch.randn(s, h, k, d)
    k_t = torch.randn(s, h, k, d)
    t = torch.linspace(-0.3, 0.4, k).unsqueeze(0).expand(s, k)
    freqs = math.pi * torch.logspace(0.0, math.log10(200.0), d // 2)

    def scores_at(times: torch.Tensor) -> torch.Tensor:
        ang = times.unsqueeze(-1) * freqs
        qr, kr = _apply_continuous_rope(q, k_t, ang.cos().unsqueeze(1), ang.sin().unsqueeze(1))
        return torch.matmul(qr, kr.transpose(-2, -1))

    s0 = scores_at(t)
    s_shifted = scores_at(t + 0.173)
    s_scaled = scores_at(t * 1.5)
    assert torch.allclose(s0, s_shifted, atol=1e-4)
    assert not torch.allclose(s0, s_scaled, atol=1e-2)


@pytest.mark.unit
def test_graph_gps_config_validation_and_checkpoint_roundtrip(tmp_path: Path) -> None:
    with pytest.raises(ValidationError, match="node_rpeak_time"):
        ModelConfig(
            beat_encoder=BeatEncoderConfig(method="graph_gps"),
            node_rpeak_time=False,
        )
    with pytest.raises(ValidationError, match="node_rpeak_time"):
        ModelConfig(node_geom_features=True, node_rpeak_time=False)
    with pytest.raises(ValidationError, match="even"):
        ModelConfig(
            hidden_channels=12,
            axial_heads=4,
            beat_encoder=BeatEncoderConfig(
                method="graph_gps",
                graph_gps=GraphGpsBeatEncoderConfig(heads=4),
            ),
            node_rpeak_time=True,
        )
    with pytest.raises(ValidationError):
        GraphGpsBeatEncoderConfig(layerscale_init=float("inf"))
    with pytest.raises(ValidationError):
        GraphGpsBeatEncoderConfig(ffn_mult=float("inf"))
    gine_model = ModelConfig(
        hidden_channels=32,
        beat_encoder=BeatEncoderConfig(method="gine"),
        node_rpeak_time=True,
        phase1_readout="regional",
    ).build(num_classes=6, num_leads=4)
    clean_hparams = {k: v for k, v in gine_model.hparams.items() if v is not None}
    assert "node_geom_features" not in clean_hparams
    assert "beat_encoder_attn_dropout" not in clean_hparams
    assert "beat_encoder_layerscale_init" not in clean_hparams
    assert "beat_encoder_ffn_mult" not in clean_hparams

    cfg = ModelConfig(
        hidden_channels=32,
        beat_encoder=BeatEncoderConfig(
            method="graph_gps",
            layers=2,
            graph_gps=GraphGpsBeatEncoderConfig(
                mlp_hidden=64,
                heads=4,
                attn_dropout=0.05,
                layerscale_init=0.1,
                ffn_mult=2.0,
            ),
        ),
        node_rpeak_time=True,
        node_geom_features=True,
        phase1_readout="regional",
    )
    model = cfg.build(num_classes=6, num_leads=4)
    assert isinstance(model.subgraph_encoder, BeatGraphGPS)
    assert model.subgraph_encoder.input_proj.in_features == 6

    batch = _synthetic_batch(num_exams=2, num_leads=4, beats_per_lead=3)

    model.train()
    out_train = model(**batch)  # type: ignore[arg-type]
    assert out_train.logits.shape == (2, 6)
    assert torch.isfinite(out_train.logits).all()
    out_train.logits.sum().backward()
    for name, p in model.named_parameters():
        assert p.grad is not None, f"missing grad on {name}"
        assert torch.isfinite(p.grad).all(), f"non-finite grad on {name}"

    model.eval()
    with torch.no_grad():
        out_fast = model(**batch, return_attention=False)  # type: ignore[arg-type]
        out_attn = model(**batch, return_attention=True)  # type: ignore[arg-type]
    assert torch.allclose(out_fast.logits, out_attn.logits, atol=1e-5)
    assert out_attn.attention is not None
    assert out_attn.attention.intra_beat is not None
    assert len(out_attn.attention.intra_beat) == 2
    num_subgraphs = batch["subgraph_lead"].size(0)  # type: ignore[union-attr]
    for w in out_attn.attention.intra_beat:
        assert w.shape == (num_subgraphs, 4, 20, 20)
        assert torch.allclose(w[1, :, :17, :17].sum(dim=-1), torch.ones(4, 17), atol=1e-5)
        assert (w[1, :, :17, 17:] == 0.0).all()
        assert (w[1, :, 17:, :] == 0.0).all()

    ckpt_path = tmp_path / "graph_gps.pt"
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt)
    fp = DatasetFingerprint(
        sampling_rate=300,
        node_feature_names=("amplitude", "t_norm_beat"),
        edge_attr_names=("delta_t", "delta_y"),
        amplitude_normalization="p95_lead_median",
        graph_type="natural",
        graph_x_axis="time_int",
        node_reduction="vw_pip",
        num_leads=4,
        num_classes=6,
        class_names=("1dAVb", "RBBB", "LBBB", "SB", "AF", "ST"),
    )
    from config.train_models import SubgraphRepresentationConfig

    save_checkpoint(
        ckpt_path,
        model=model,
        optimizer=opt,
        scheduler=sched,
        epoch=1,
        metric_dict={"val/f1/macro": 0.5},
        thresholds=np.full(6, 0.5),
        class_names=("1dAVb", "RBBB", "LBBB", "SB", "AF", "ST"),
        dataset_fingerprint=fp,
        symmetrize_edges=False,
        subgraph_representation=SubgraphRepresentationConfig(adjacency="dual_visibility"),
        split_record=SplitRecord(
            name="split_patient_free",
            sorted_exam_ids_sha256="0" * 64,
            part=np.zeros(2, dtype=np.uint8),
        ),
    )
    rebuilt, _ = reconstruct_model_from_ckpt(ckpt_path)
    rebuilt.eval()
    with torch.no_grad():
        out_rebuilt = rebuilt(**batch)  # type: ignore[arg-type]
        max_k = int(torch.bincount(batch["subgraph_node_batch"]).max().item())
        out_hint = rebuilt(**batch, max_beat_nodes=max_k)  # type: ignore[arg-type]
    assert torch.equal(out_fast.logits, out_rebuilt.logits)
    assert torch.equal(out_fast.logits, out_hint.logits)


@pytest.mark.gpu
def test_beat_graph_gps_cuda_triton_and_compile(monkeypatch: pytest.MonkeyPatch) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    import models.gine_block as gb

    triton_calls = 0
    pyg_calls = 0
    orig_kernel = gb.gine_block
    orig_pyg = GINEConv.forward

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

    cfg = ModelConfig(
        hidden_channels=128,
        beat_encoder=BeatEncoderConfig(
            method="graph_gps",
            layers=3,
            graph_gps=GraphGpsBeatEncoderConfig(mlp_hidden=256, heads=4),
        ),
        node_rpeak_time=True,
        node_geom_features=True,
        phase1_readout="regional",
    )
    model = cfg.build(num_classes=6, num_leads=12).cuda()
    batch = _synthetic_batch(num_exams=4, num_leads=12, beats_per_lead=6, device="cuda")

    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
        out = model(**batch)  # type: ignore[arg-type]
        loss = out.logits.sum()
    loss.backward()

    assert triton_calls == 3, f"expected 3 fused Triton GINE calls, got {triton_calls}"
    assert pyg_calls == 0, f"expected 0 PyG GINEConv calls on CUDA, got {pyg_calls}"
    assert torch.isfinite(out.logits).all()

    compiled = torch.compile(model, dynamic=True)
    model.zero_grad(set_to_none=True)
    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
        out_c = compiled(**batch)  # type: ignore[arg-type]
        out_c.logits.sum().backward()
    assert torch.isfinite(out_c.logits).all()
