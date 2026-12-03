from __future__ import annotations

import numpy as np
import pytest

from dataset.edge_attrs import compute_edge_attrs
from dataset.graph_ops import build_visibility_graph

pytestmark = pytest.mark.unit


def test_vg_unknown_type_raises():
    y = np.zeros(10, dtype=np.float32)
    with pytest.raises(ValueError, match="Unknown graph_type"):
        build_visibility_graph(y, graph_type="circular")


def test_vg_time_axis_changes_natural_topology():
    """The canonical 3-point example: B blocks A→C in index space but not in time space.

    A(t=0, y=1.0), B(t=2.5, y=0.9), C(t=82.5, y=0.0). In index space B sits at
    the midpoint, where the A→C sight line is at 0.5 < 0.9 → blocked. In time
    space B is almost on top of A, where the line is at ~0.97 > 0.9 → visible.
    """
    y = np.array([1.0, 0.9, 0.0], dtype=np.float32)
    x = np.array([0.0, 2.5, 82.5], dtype=np.float64)

    index_edges = {tuple(p) for p in build_visibility_graph(y, graph_type="natural").T.tolist()}
    time_edges = {tuple(p) for p in build_visibility_graph(y, graph_type="natural", x=x).T.tolist()}

    assert (0, 2) not in index_edges
    assert (0, 2) in time_edges


def test_vg_uniform_x_matches_default():
    rng = np.random.default_rng(5)
    y = rng.standard_normal(40).astype(np.float32)
    default_edges = build_visibility_graph(y, graph_type="natural")
    uniform_x_edges = build_visibility_graph(
        y, graph_type="natural", x=np.arange(len(y), dtype=np.float64)
    )
    assert np.array_equal(default_edges, uniform_x_edges)


def test_vg_x_scale_invariance():
    """Visibility is invariant under a positive uniform x-scale (samples vs seconds)."""
    rng = np.random.default_rng(6)
    y = rng.standard_normal(30).astype(np.float32)
    x_samples = np.sort(rng.choice(np.arange(300), size=30, replace=False)).astype(np.float64)
    edges_samples = build_visibility_graph(y, graph_type="natural", x=x_samples)
    edges_seconds = build_visibility_graph(y, graph_type="natural", x=x_samples / 400.0)
    assert np.array_equal(edges_samples, edges_seconds)


def test_vg_horizontal_insensitive_to_x():
    """The horizontal criterion depends on node order alone, not x spacing."""
    rng = np.random.default_rng(7)
    y = rng.standard_normal(30).astype(np.float32)
    x = np.cumsum(rng.uniform(0.5, 30.0, size=30)).astype(np.float64)
    default_edges = build_visibility_graph(y, graph_type="horizontal")
    x_edges = build_visibility_graph(y, graph_type="horizontal", x=x)
    assert np.array_equal(default_edges, x_edges)


@pytest.mark.parametrize("graph_type", ["natural", "horizontal"])
@pytest.mark.parametrize("irregular_x", [False, True], ids=["index", "irregular-x"])
def test_vg_x_invariants_hold(graph_type: str, irregular_x: bool):
    rng = np.random.default_rng(8)
    y = rng.standard_normal(50).astype(np.float32)
    x = np.cumsum(rng.uniform(0.5, 30.0, size=50)).astype(np.float64) if irregular_x else None
    edges = build_visibility_graph(y, graph_type=graph_type, x=x)
    src, dst = edges[0], edges[1]
    assert np.all(src < dst)
    pairs = edges.T
    assert len(pairs) == len(np.unique(pairs, axis=0))
    expected_order = np.lexsort((pairs[:, 1], pairs[:, 0]))
    assert np.array_equal(expected_order, np.arange(len(pairs)))


def test_vg_x_length_mismatch_raises():
    y = np.zeros(5, dtype=np.float32)
    with pytest.raises(ValueError, match="entries"):
        build_visibility_graph(y, graph_type="natural", x=np.arange(4, dtype=np.float64))


def test_vg_x_not_increasing_raises():
    y = np.zeros(3, dtype=np.float32)
    with pytest.raises(ValueError, match="strictly increasing"):
        build_visibility_graph(
            y, graph_type="natural", x=np.array([0.0, 2.0, 2.0], dtype=np.float64)
        )


def test_edge_attrs_delta_t_uses_real_node_t():
    """delta_t must NOT be (j - i) / sampling_rate; it must be node_t[dst] - node_t[src]."""
    edge_index = np.array([[0, 1], [3, 2]], dtype=np.int64)
    node_t = np.array([0.0, 0.1, 0.4, 0.99], dtype=np.float32)
    node_x = np.array([[1.0], [2.0], [3.0], [4.0]], dtype=np.float32)
    out = compute_edge_attrs(edge_index, node_t, node_x, ["delta_t"])
    np.testing.assert_allclose(out[:, 0], np.array([0.99, 0.3], dtype=np.float32), rtol=1e-6)


def test_edge_attrs_delta_y_uses_only_amplitude_column():
    """Even if node_x has multiple feature columns, delta_y must read column 0."""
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


def test_edge_attrs_validate_false_matches_validated_values():
    """validate=False (the hot path) must compute the same values as validate=True."""
    node_t = np.array([0.0, 0.1, 0.2], dtype=np.float32)
    node_x = np.array([[1.0], [2.0], [3.0]], dtype=np.float32)
    good = np.array([[0, 1], [1, 2]], dtype=np.int64)
    np.testing.assert_array_equal(
        compute_edge_attrs(good, node_t, node_x, ["delta_t", "delta_y"], validate=False),
        compute_edge_attrs(good, node_t, node_x, ["delta_t", "delta_y"]),
    )


def test_edge_attrs_unknown_attr_raises():
    edge_index = np.array([[0], [1]], dtype=np.int64)
    node_t = np.array([0.0, 0.1], dtype=np.float32)
    node_x = np.array([[1.0], [2.0]], dtype=np.float32)
    with pytest.raises(ValueError, match="Unknown edge attr"):
        compute_edge_attrs(edge_index, node_t, node_x, ["slope"])


def test_edge_attrs_empty_edge_index():
    edge_index = np.empty((2, 0), dtype=np.int64)
    node_t = np.array([0.0, 0.1], dtype=np.float32)
    node_x = np.array([[1.0], [2.0]], dtype=np.float32)
    out = compute_edge_attrs(edge_index, node_t, node_x, ["delta_t", "delta_y"])
    assert out.shape == (0, 2)
    assert out.dtype == np.float32


def test_edge_attrs_empty_attr_list():
    edge_index = np.array([[0], [1]], dtype=np.int64)
    node_t = np.array([0.0, 0.1], dtype=np.float32)
    node_x = np.array([[1.0], [2.0]], dtype=np.float32)
    out = compute_edge_attrs(edge_index, node_t, node_x, [])
    assert out.shape == (1, 0)


def test_edge_attrs_node_x_must_be_2d():
    edge_index = np.array([[0], [1]], dtype=np.int64)
    node_t = np.array([0.0, 0.1], dtype=np.float32)
    node_x = np.array([1.0, 2.0], dtype=np.float32)
    with pytest.raises(ValueError, match="node_x must be 2-D"):
        compute_edge_attrs(edge_index, node_t, node_x, ["delta_y"])


def test_edge_attrs_invalid_edge_index_shape():
    edge_index = np.array([0, 1, 2], dtype=np.int64)
    node_t = np.array([0.0, 0.1, 0.2], dtype=np.float32)
    node_x = np.array([[1.0], [2.0], [3.0]], dtype=np.float32)
    with pytest.raises(ValueError, match=r"shape \[2, E\]"):
        compute_edge_attrs(edge_index, node_t, node_x, ["delta_t"])


def _build_visibility_graph_reference(y: np.ndarray, graph_type: str = "natural") -> np.ndarray:
    """Reference implementation using the np.unique(pairs, axis=0) path.

    Kept here only to verify bit-identity with the optimised implementation.
    Do NOT use outside of tests.
    """
    from ts2vg import HorizontalVG, NaturalVG

    if graph_type == "natural":
        vg = NaturalVG()
    elif graph_type == "horizontal":
        vg = HorizontalVG()
    else:
        raise ValueError(f"Unknown graph_type={graph_type!r}")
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


@pytest.mark.parametrize("graph_type", ["natural", "horizontal"])
def test_vg_optimised_equals_reference(graph_type: str):
    """Optimised 1-D-key implementation must be bit-identical to the reference
    np.unique(axis=0) implementation across ~200 randomised input signals
    (including degenerate cases: empty, 1-node, 2-node, flat, duplicate amplitudes).
    """
    rng = np.random.default_rng(42)
    signals = _make_random_signals(rng)

    for _ in range(200 - len(signals)):
        n = int(rng.integers(0, 80))
        signals.append(rng.standard_normal(n).astype(np.float32))

    for i, y in enumerate(signals):
        ref = _build_visibility_graph_reference(y, graph_type=graph_type)
        opt = build_visibility_graph(y, graph_type=graph_type)

        assert opt.dtype == np.int64, f"signal {i} (len={len(y)}): dtype mismatch {opt.dtype}"
        assert opt.ndim == 2 and opt.shape[0] == 2, (
            f"signal {i} (len={len(y)}): shape mismatch {opt.shape}"
        )
        assert opt.flags["C_CONTIGUOUS"], f"signal {i} (len={len(y)}): not C-contiguous"
        assert np.array_equal(opt, ref), (
            f"signal {i} (len={len(y)}, graph_type={graph_type!r}): "
            f"values differ\nref=\n{ref}\nopt=\n{opt}"
        )
