from __future__ import annotations

import numpy as np
import pytest

from dataset.edge_attrs import compute_edge_attrs
from dataset.graph_ops import build_visibility_graph

pytestmark = pytest.mark.unit


def test_edge_attrs_delta_t_uses_real_node_t():
    edge_index = np.array([[0, 1], [3, 2]], dtype=np.int64)
    node_t = np.array([0.0, 0.1, 0.4, 0.99], dtype=np.float32)
    node_x = np.array([[1.0], [2.0], [3.0], [4.0]], dtype=np.float32)
    out = compute_edge_attrs(edge_index, node_t, node_x, ["delta_t"])
    np.testing.assert_allclose(out[:, 0], np.array([0.99, 0.3], dtype=np.float32), rtol=1e-6)


def test_edge_attrs_delta_y_uses_only_amplitude_column():
    edge_index = np.array([[0], [1]], dtype=np.int64)
    node_t = np.array([0.0, 0.1], dtype=np.float32)
    node_x = np.array([[1.0, 0.0], [5.0, 1.0]], dtype=np.float32)
    out = compute_edge_attrs(edge_index, node_t, node_x, ["delta_y"])
    np.testing.assert_allclose(out[:, 0], np.array([4.0], dtype=np.float32))


def test_edge_attrs_violates_src_lt_dst_raises():
    edge_index = np.array([[2], [1]], dtype=np.int64)
    node_t = np.array([0.0, 0.1, 0.2], dtype=np.float32)
    node_x = np.array([[1.0], [2.0], [3.0]], dtype=np.float32)
    with pytest.raises(ValueError, match="src < dst"):
        compute_edge_attrs(edge_index, node_t, node_x, ["delta_t"])


def _build_visibility_graph_reference(y: np.ndarray) -> np.ndarray:
    from ts2vg import NaturalVG

    vg = NaturalVG()
    sig = np.ascontiguousarray(np.asarray(y, dtype=np.float64).reshape(-1))
    vg.build(sig)
    edges = vg.edges or []
    if not edges:
        return np.empty((2, 0), dtype=np.int64)
    arr = np.asarray(edges, dtype=np.int64)
    src = np.minimum(arr[:, 0], arr[:, 1])
    dst = np.maximum(arr[:, 0], arr[:, 1])
    pairs = np.column_stack([src, dst])
    pairs = np.unique(pairs, axis=0)
    keep = pairs[:, 0] < pairs[:, 1]
    pairs = pairs[keep]
    return np.ascontiguousarray(pairs.T)


def _make_random_signals(rng: np.random.Generator) -> list[np.ndarray]:
    signals: list[np.ndarray] = []
    for n in (0, 1, 2, 3):
        signals.append(rng.standard_normal(n).astype(np.float32))
    for n in (5, 10, 20):
        signals.append(np.zeros(n, dtype=np.float32))
    y = np.tile(np.array([0.0, 1.0, 0.5], dtype=np.float32), 7)
    signals.append(y)
    for n in (4, 8, 10, 15, 20, 30, 40, 60, 80, 100, 150, 200):
        signals.append(rng.standard_normal(n).astype(np.float32))
    signals.append(rng.standard_normal(25).astype(np.float64))
    signals.append(rng.integers(-100, 100, size=30).astype(np.float32))
    return signals


def test_vg_optimised_equals_reference():
    rng = np.random.default_rng(42)
    signals = _make_random_signals(rng)

    for _ in range(200 - len(signals)):
        n = int(rng.integers(0, 80))
        signals.append(rng.standard_normal(n).astype(np.float32))

    for i, y in enumerate(signals):
        ref = _build_visibility_graph_reference(y)
        opt = build_visibility_graph(y)

        assert opt.dtype == np.int64, f"signal {i} (len={len(y)}): dtype mismatch {opt.dtype}"
        assert opt.ndim == 2 and opt.shape[0] == 2, (
            f"signal {i} (len={len(y)}): shape mismatch {opt.shape}"
        )
        assert opt.flags["C_CONTIGUOUS"], f"signal {i} (len={len(y)}): not C-contiguous"
        assert np.array_equal(opt, ref), (
            f"signal {i} (len={len(y)}): values differ\nref=\n{ref}\nopt=\n{opt}"
        )
