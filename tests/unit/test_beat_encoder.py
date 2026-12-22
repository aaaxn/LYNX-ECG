from __future__ import annotations

import math
from typing import get_args

import numpy as np
import pytest
import torch

from lynx_ecg.config.training import BeatEncoderType
from lynx_ecg.data.visibility import dual_visibility_edges, upper_visibility_edges
from lynx_ecg.model.beat_encoder import (
    BeatGraphEncoder,
    _dense_layout,
    _pair_codes,
    node_geometry,
    pair_features,
)
from tests.fixtures.training import CHAIN, CPU, DUAL, tiny_model, whole_dataset, write_graph_file

pytestmark = pytest.mark.unit


@pytest.fixture(scope="module")
def graph_file(tmp_path_factory: pytest.TempPathFactory):
    return write_graph_file(tmp_path_factory.mktemp("beat_encoder") / "exams.h5", n_exams=4)


def _encoder() -> BeatGraphEncoder:
    torch.manual_seed(0)
    return BeatGraphEncoder(2, 16, 32, 2, 2, 2, 0.0, 0.0, 0.1, 2.0, "graph_attention").eval()


def test_pair_codes_match_exact_visibility_graphs() -> None:
    rng = np.random.default_rng(7)
    beats = [
        (np.array([117, 119, 121], np.uint16), np.array([61, -727, -1515], np.int16)),
        (np.array([0, 157, 180], np.uint16), np.array([-32768, 24339, 32705], np.int16)),
    ]
    for _ in range(15):
        k = int(rng.integers(6, 21))
        t = np.sort(rng.choice(300, size=k, replace=False)).astype(np.uint16)
        beats.append((t, rng.integers(-2000, 2000, size=k, dtype=np.int16)))

    batches, t_all, y_all, edges, attrs, exact = [], [], [], [], [], []
    offset = 0
    for bi, (t_u16, y_i16) in enumerate(beats):
        k = len(t_u16)
        t_s, y_f = t_u16.astype(np.float32) / 300.0, y_i16.astype(np.float32) / 256.0
        ptr = np.array([0, k], dtype=np.int64)
        e_up, _ = upper_visibility_edges(t_u16, y_i16, ptr)
        e_dual, _ = dual_visibility_edges(t_u16, y_i16, ptr)
        edges.append(e_dual.astype(np.int64) + offset)
        attrs.append(
            np.stack([t_s[e_dual[1]] - t_s[e_dual[0]], y_f[e_dual[1]] - y_f[e_dual[0]]], -1)
        )
        batches.append(np.full(k, bi, dtype=np.int64))
        t_all.append(t_s)
        y_all.append(y_f)
        exact.append((k, e_up, e_dual))
        offset += k

    batch = torch.from_numpy(np.concatenate(batches)).long()
    offsets = torch.searchsorted(batch, torch.arange(len(beats) + 1))
    pos, valid = _dense_layout(batch, offsets, int(offsets.diff().max()))
    ei = torch.from_numpy(np.concatenate(edges, axis=1)).long()
    ea = torch.from_numpy(np.concatenate(attrs)).float()
    codes = _pair_codes(batch, pos, valid, ei, ea)
    dt, dy = torch.zeros(valid.shape), torch.zeros(valid.shape)
    dt[batch, pos] = torch.from_numpy(np.concatenate(t_all))
    dy[batch, pos] = torch.from_numpy(np.concatenate(y_all))
    pf = pair_features(dt, dy, valid, codes)

    assert codes[0, 0, 2].item() == 0 and codes[1, 0, 2].item() == 2
    for bi, (k, e_up, e_dual) in enumerate(exact):
        up = set(zip(e_up[0].tolist(), e_up[1].tolist(), strict=True))
        dual = set(zip(e_dual[0].tolist(), e_dual[1].tolist(), strict=True))
        adj = {(i, i + 1) for i in range(k - 1)}
        for i in range(k):
            assert codes[bi, i, i].item() == 0
            for j in range(i + 1, k):
                want = 1 if (i, j) in adj else 2 if (i, j) in up else 3 if (i, j) in dual else 0
                assert codes[bi, i, j].item() == want and codes[bi, j, i].item() == want
                assert [bool(pf[bi, i, j, c]) for c in (3, 4, 5)] == [want == m for m in (1, 2, 3)]


def test_node_geometry_boundaries_no_leak_and_slope() -> None:
    x = torch.tensor([[0.0, 0.0], [1.0, 0.5], [0.0, 1.0], [2.0, 0.0], [3.0, 1.0]])
    t = torch.tensor([-0.1, 0.0, 0.2, -0.05, 0.05])
    batch = torch.tensor([0, 0, 0, 1, 1])
    geom = node_geometry(x, t, batch)
    assert geom.shape == (5, 3)
    s01 = math.asinh(0.04 * 1.0 / (0.1 + 0.01))
    s12 = math.asinh(0.04 * (-1.0) / (0.2 + 0.01))
    assert geom[0, 0].item() == 0.0 and geom[0, 1].item() == pytest.approx(s01, rel=1e-5)
    assert geom[1].tolist() == pytest.approx([s01, s12, math.log1p(15.0)], rel=1e-5)
    assert geom[2, 1].item() == 0.0 and geom[3, 0].item() == 0.0 and geom[4, 1].item() == 0.0

    x_mut, t_mut = x.clone(), t.clone()
    x_mut[3:, 0] += 50.0
    t_mut[3:] += 10.0
    torch.testing.assert_close(node_geometry(x_mut, t_mut, batch)[:3], geom[:3], atol=0, rtol=0)
    assert torch.equal(node_geometry(x[:1], t[:1], batch[:1]), torch.zeros(1, 3))


def test_rotary_embedding_is_shift_invariant() -> None:
    enc = _encoder()
    dense = torch.randn(2, 7, 16)
    valid = torch.ones((2, 7), dtype=torch.bool)
    bias = torch.zeros(2, 2, 7, 7)
    times = torch.linspace(-0.3, 0.4, 7).unsqueeze(0).expand(2, 7)

    def attend(ts: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        ang = ts[:, None, :, None] * enc.rope_freqs
        with torch.no_grad():
            out, w = enc.gps_layers[0].attend(dense, ang.cos(), ang.sin(), bias, valid, export=True)
        assert w is not None
        return out, w

    out0, w0 = attend(times)
    out_s, w_s = attend(times + 0.173)
    torch.testing.assert_close(w_s, w0, atol=1e-5, rtol=0)
    torch.testing.assert_close(out_s, out0, atol=1e-5, rtol=0)
    assert not torch.allclose(attend(times * 1.5)[1], w0, atol=1e-3)


@pytest.mark.parametrize("encoder", get_args(BeatEncoderType))
def test_beat_encoder_types_gradients_and_edge_dependence(
    graph_file, encoder: BeatEncoderType
) -> None:
    dual = whole_dataset(graph_file, DUAL).__getitems__([0, 1]).model_inputs(CPU)
    chain = whole_dataset(graph_file, CHAIN).__getitems__([0, 1]).model_inputs(CPU)
    model = tiny_model(0, beat_encoder_type=encoder)

    model.train()
    model(**dual).logits.square().sum().backward()
    for name, p in model.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name

    model.eval()
    no_edges = {**dual, "edge_index": dual["edge_index"][:, :0], "edge_attr": dual["edge_attr"][:0]}
    with torch.no_grad():
        base = model(**dual).logits
        from_chain = model(**chain).logits
        without = model(**no_edges).logits
    ignores = encoder in ("attention", "pointwise")
    assert torch.equal(base, from_chain) == ignores and torch.equal(base, without) == ignores


def test_padding_invariance_and_fixed_pair_codes_recovery(graph_file) -> None:
    inp = whole_dataset(graph_file, DUAL).__getitems__([0, 1]).model_inputs(CPU)
    enc = _encoder()
    batch, num_graphs = inp["subgraph_node_batch"], int(inp["subgraph_lead"].size(0))
    mask = batch == 0
    k, e_mask = int(mask.sum()), mask[inp["edge_index"][0]]
    args = (inp["x"], inp["edge_index"], inp["edge_attr"])
    kw = {"batch": batch, "num_graphs": num_graphs, "node_rpeak_t": inp["node_rpeak_t"]}

    one = (inp["x"][mask], inp["edge_index"][:, e_mask], inp["edge_attr"][e_mask])
    one_kw = {"batch": batch[mask], "num_graphs": 1, "node_rpeak_t": inp["node_rpeak_t"][mask]}
    with torch.no_grad():
        alone, a_maps = enc(*one, **one_kw, return_attention=True)
        batched, b_maps = enc(
            *args, **kw, max_beat_nodes=inp["max_beat_nodes"] + 6, return_attention=True
        )
    torch.testing.assert_close(batched[mask], alone, atol=1e-5, rtol=0)
    torch.testing.assert_close(b_maps[0][0, :, :k, :k], a_maps[0][0], atol=1e-5, rtol=0)
    assert (b_maps[0][0, :, k:, :] == 0).all() and (b_maps[0][0, :, :, k:] == 0).all()

    zeros = torch.zeros_like(inp["edge_attr"])
    with torch.no_grad():
        before = enc(inp["x"], inp["edge_index"], zeros, **kw)[0]
        with enc.fixed_pair_codes(inp["edge_attr"]):
            inside = enc(inp["x"], inp["edge_index"], zeros, **kw)[0]
    assert not torch.allclose(before, inside, atol=1e-4)

    with pytest.raises(RuntimeError, match="boom"), enc.fixed_pair_codes(inp["edge_attr"]):
        raise RuntimeError("boom")
    assert enc._code_edge_attr is None
    with torch.no_grad():
        after = enc(inp["x"], inp["edge_index"], zeros, **kw)[0]
    torch.testing.assert_close(after, before, atol=0, rtol=0)
