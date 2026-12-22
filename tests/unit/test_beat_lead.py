from __future__ import annotations

import numpy as np
import pytest
import torch
from torch.nn import functional as F  # noqa: N812
from torch_geometric.utils import scatter

from lynx_ecg.model.beat_lead import (
    NUM_RHYTHM_FEATURES,
    REGION_WINDOWS_S,
    ClassQueryPool,
    IntervalEncoder,
    RegionalReadout,
    rhythm_features,
)
from tests.fixtures.training import CPU, tiny_model, whole_dataset, write_graph_file

pytestmark = pytest.mark.unit


@pytest.fixture(scope="module")
def graph_file(tmp_path_factory: pytest.TempPathFactory):
    return write_graph_file(tmp_path_factory.mktemp("beat_lead") / "exams.h5", n_exams=8)


def test_regional_readout_window_borders() -> None:
    torch.manual_seed(0)
    ro = RegionalReadout(channels=4)
    with torch.no_grad():
        ro.proj.weight.zero_()
        ro.proj.bias.zero_()
        for r in range(len(REGION_WINDOWS_S)):
            ro.proj.weight[r, r * 4] = 1.0

    borders = torch.tensor([-0.56, -0.55, -0.22, -0.06, 0.12, 0.45])
    h = torch.zeros((len(borders), 4))
    h[:, 0] = 1.0
    out, gate = ro(h, borders, torch.arange(len(borders)), len(borders))
    torch.testing.assert_close(out, F.pad(torch.eye(4), (0, 0, 1, 1)), atol=0, rtol=0)
    torch.testing.assert_close(gate, torch.ones(len(borders)))


def _numpy_rhythm_features(times: np.ndarray, valid: np.ndarray) -> np.ndarray:
    rows = []
    for exam_t, exam_v in zip(times, valid, strict=True):
        rrs, diffs = [], []
        for lead_t, lead_v in zip(exam_t, exam_v, strict=True):
            ts = lead_t[lead_v]
            if len(ts) >= 2:
                rr = np.clip(np.diff(ts), 0.15, 3.0)
                rrs.append(rr)
                if len(rr) >= 2:
                    diffs.append(np.diff(rr))
        if rrs:
            all_rr = np.concatenate(rrs)
            ranked = np.sort(all_rr)
            n = len(ranked)
            low, med, high = ranked[n // 10], ranked[n * 5 // 10], ranked[n * 9 // 10]
            rmssd = float(np.sqrt(np.mean(np.concatenate(diffs) ** 2))) if diffs else 0.0
            cv = float(np.std(all_rr) / np.mean(all_rr))
            first6 = [np.log(med), 0.6 / med, 0.6 / high, 0.6 / low, cv, rmssd]
        else:
            first6 = [0.0] * 6
        beats = float(np.log1p(exam_v.sum() / max(int(exam_v[:, 0].sum()), 1)))
        vt = exam_t[exam_v]
        span = float(max(vt.max() - vt.min(), 0.0) / 10.0) if vt.size else 0.0
        rows.append([*first6, beats, span])
    return np.asarray(rows, dtype=np.float32)


def test_rhythm_features_match_numpy_reference() -> None:
    exams = [
        [[0.2, 0.3, 1.2, 2.0, 5.5], [0.4, 1.1, 1.9, 2.6], [0.3, 0.9, 1.7]],
        [[0.5, 1.3, 2.1, 2.9], [], [0.6, 1.5, 2.4]],
        [[0.4, 1.2], [0.5, 1.4], []],
        [[0.7], [], []],
        [[], [], []],
    ]
    times = np.zeros((len(exams), 3, 5), dtype=np.float32)
    valid = np.zeros((len(exams), 3, 5), dtype=bool)
    for b, leads in enumerate(exams):
        for lead, beats in enumerate(leads):
            times[b, lead, : len(beats)] = beats
            valid[b, lead, : len(beats)] = True

    got = rhythm_features(torch.from_numpy(times), torch.from_numpy(valid))
    assert got.shape == (len(exams), NUM_RHYTHM_FEATURES) and torch.isfinite(got).all()
    np.testing.assert_allclose(got.numpy(), _numpy_rhythm_features(times, valid), atol=1e-6)


def test_interval_encoder_padding_and_time_shift_invariance() -> None:
    torch.manual_seed(0)
    enc = IntervalEncoder(16).eval()
    times = torch.zeros((2, 3, 4))
    times[0, 0] = torch.tensor([0.0, 0.8, 1.6, 2.4])
    times[0, 1, :2], times[1, 0, 0] = torch.tensor([0.2, 1.0]), 0.4
    valid = torch.zeros((2, 3, 4), dtype=torch.bool)
    valid[0, 0], valid[0, 1, :2], valid[1, 0, 0] = True, True, True
    padded_t = torch.cat([times, torch.full((2, 3, 5), 99.0)], dim=2)
    padded_v = torch.cat([valid, torch.zeros((2, 3, 5), dtype=torch.bool)], dim=2)
    irregular = times.clone()
    irregular[0, 0] = torch.tensor([0.0, 0.5, 1.7, 2.4])

    with torch.no_grad():
        base, padded = enc(times, valid), enc(padded_t, padded_v)
        shifted, changed = enc(times + 3.7, valid), enc(irregular, valid)
    assert torch.isfinite(base).all()
    torch.testing.assert_close(padded, base, atol=1e-6, rtol=0)
    torch.testing.assert_close(shifted, base, atol=1e-5, rtol=0)
    assert not torch.allclose(changed[0], base[0], atol=1e-4)


def test_absent_leads_and_empty_exam(graph_file) -> None:
    torch.manual_seed(0)
    pool = ClassQueryPool(16, 6, 2, hidden_multiplier=0.5, dropout=0.0).eval()
    leads = torch.randn(2, 3, 16)
    present = torch.tensor([[True, False, True], [False, False, False]])
    mutated = leads.clone()
    mutated[0, 1], mutated[1] = torch.randn(16) * 1e4, torch.randn(3, 16) * 1e4

    with torch.no_grad():
        logits, attn = pool(leads, present)
        logits_mut, attn_mut = pool(mutated, present)
    torch.testing.assert_close(logits_mut, logits, atol=1e-6, rtol=0)
    assert (attn[0, :, 1] == 0).all() and (attn_mut[0, :, 1] == 0).all()
    assert torch.isfinite(logits[1]).all() and (attn[1] == 0).all()

    inp = whole_dataset(graph_file).__getitems__([0]).model_inputs(CPU)
    ng = int((inp["subgraph_lead"] == 0).sum())
    nn_ = int((inp["subgraph_node_batch"] < ng).sum())
    ne = int((inp["edge_index"][0] < nn_).sum())
    one_lead = {**inp, "edge_index": inp["edge_index"][:, :ne], "edge_attr": inp["edge_attr"][:ne]}
    for k in ("x", "node_rpeak_t", "subgraph_node_batch"):
        one_lead[k] = inp[k][:nn_]
    for k in ("subgraph_lead", "subgraph_exam", "beat_feat", "beat_rpeak_t"):
        one_lead[k] = inp[k][:ng]
    with torch.no_grad():
        out = tiny_model(0).eval()(**one_lead, return_attention=True)
    assert out.attention is not None
    assert (out.attention.inter_lead_per_class[0, :, 1] == 0).all()
    assert (out.attention.lead_self_attn[0][0, :, :, 1] == 0).all()

    with torch.no_grad():
        out = tiny_model(0).eval()(**(inp | {"batch_size": 2}), return_attention=True)
    assert out.logits.isfinite().all() and out.attention.lead_self_attn[0].isfinite().all()


def test_the_order_of_the_leads_in_a_batch_changes_nothing(graph_file) -> None:
    inp = whole_dataset(graph_file).__getitems__([0]).model_inputs(CPU)
    beats = torch.argsort(-inp["subgraph_lead"], stable=True)
    nodes = torch.cat([(inp["subgraph_node_batch"] == b).nonzero().flatten() for b in beats])
    swapped = inp | {k: inp[k][nodes] for k in ("x", "node_rpeak_t")}
    swapped |= {k: inp[k][beats] for k in ("subgraph_lead", "beat_feat", "beat_rpeak_t")}
    swapped["subgraph_node_batch"] = torch.argsort(beats)[inp["subgraph_node_batch"][nodes]]
    swapped["edge_index"] = torch.argsort(nodes)[inp["edge_index"]]
    model = tiny_model(0).eval()
    assert swapped["subgraph_lead"][0] > swapped["subgraph_lead"][-1]
    with torch.no_grad():
        torch.testing.assert_close(model(**swapped).logits, model(**inp).logits)


def test_batch_order_and_return_attention(graph_file) -> None:
    ds = whole_dataset(graph_file)
    model = tiny_model(0).eval()
    b012 = ds.__getitems__([0, 1, 2]).model_inputs(CPU)
    b201 = ds.__getitems__([2, 0, 1]).model_inputs(CPU)
    b1 = ds.__getitems__([1]).model_inputs(CPU)
    with torch.no_grad():
        l012, l201, l1 = model(**b012).logits, model(**b201).logits, model(**b1).logits
    torch.testing.assert_close(l201[[1, 2, 0]], l012, atol=1e-5, rtol=0)
    torch.testing.assert_close(l1[0], l012[1], atol=1e-5, rtol=0)

    b01 = ds.__getitems__([0, 1]).model_inputs(CPU)
    with torch.no_grad():
        plain, with_attn = model(**b01), model(**b01, return_attention=True)
    torch.testing.assert_close(with_attn.logits, plain.logits, atol=1e-6, rtol=0)
    attn = with_attn.attention
    assert attn is not None and attn.intra_beat and attn.lead_self_attn

    counts = torch.bincount(b01["subgraph_node_batch"], minlength=b01["subgraph_lead"].size(0))
    valid_rows = (torch.arange(attn.intra_beat[0].size(-1)) < counts[:, None]).float()
    for w in attn.intra_beat:
        sums = w.sum(dim=-1)
        torch.testing.assert_close(sums, valid_rows[:, None, :].expand_as(sums), atol=1e-5, rtol=0)
    rows = b01["subgraph_exam"] * model.num_leads + b01["subgraph_lead"]
    for vals in (
        scatter(attn.regional_gate, b01["subgraph_node_batch"], dim=0, reduce="sum"),
        scatter(attn.intra_lead_gate, rows, dim=0, dim_size=2 * model.num_leads, reduce="sum"),
        *(w.sum(dim=-1) for w in attn.lead_self_attn),
        attn.inter_lead_per_class.sum(dim=-1),
    ):
        torch.testing.assert_close(vals, torch.ones_like(vals), atol=1e-5, rtol=0)


def test_tiny_model_overfits_eight_synthetic_exams(graph_file) -> None:
    batch = whole_dataset(graph_file).__getitems__(list(range(8)))
    inputs, targets = batch.model_inputs(CPU), batch.y
    model = tiny_model(0, hidden_channels=32, dropout=0.0, head_dropout=0.0).train()
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    losses = []
    for _ in range(80):
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(model(**inputs).logits, targets)
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert losses[0] > 0.5 and losses[-1] < 0.05
