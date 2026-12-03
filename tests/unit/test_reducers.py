from __future__ import annotations

from itertools import pairwise

import numpy as np
import pytest

from dataset.reducers import (
    reduce_median_pool,
    reduce_none,
    reduce_pip_anchored,
    reduce_turning_points,
    reduce_uniform,
)

pytestmark = pytest.mark.unit


def _qrs_like(n: int, r_idx: int | None = None, amplitude: float = 1.0) -> np.ndarray:
    x = np.arange(n)
    base = 0.05 * np.sin(2 * np.pi * x / max(n - 1, 1))
    sig = base.copy()
    if r_idx is None:
        r_idx = n // 2
    if 0 <= r_idx < n:
        for k in range(-2, 3):
            j = r_idx + k
            if 0 <= j < n:
                sig[j] = base[j] + amplitude * (1.0 - abs(k) / 3.0)
    return sig.astype(np.float32)


def _output_invariants(idx: np.ndarray, n: int) -> None:
    assert idx.dtype == np.int64
    assert idx.ndim == 1
    if idx.size > 0:
        assert idx.min() >= 0
        assert idx.max() < n
    assert np.all(np.diff(idx) > 0), "indices must be strictly increasing (sorted, unique)"


def test_none_returns_arange():
    y = np.zeros(50, dtype=np.float32)
    out = reduce_none(y)
    assert np.array_equal(out, np.arange(50, dtype=np.int64))
    _output_invariants(out, 50)


def test_none_empty_signal():
    y = np.zeros(0, dtype=np.float32)
    out = reduce_none(y)
    assert out.shape == (0,)
    assert out.dtype == np.int64


def test_uniform_n_greater_than_k_returns_k():
    y = _qrs_like(70)
    out = reduce_uniform(y, target_nodes=30)
    assert out.size == 30
    assert out[0] == 0
    assert out[-1] == 69
    _output_invariants(out, len(y))


def test_uniform_round_not_floor():
    """linspace(0, 9, 4) = [0, 3, 6, 9]; round() preserves these exactly."""
    y = np.zeros(10, dtype=np.float32)
    out = reduce_uniform(y, target_nodes=4)
    assert np.array_equal(out, np.array([0, 3, 6, 9], dtype=np.int64))


def test_uniform_n_equals_k_returns_all():
    y = _qrs_like(30)
    out = reduce_uniform(y, target_nodes=30)
    assert np.array_equal(out, np.arange(30, dtype=np.int64))


def test_uniform_n_less_than_k_returns_all():
    y = _qrs_like(15)
    out = reduce_uniform(y, target_nodes=30)
    assert np.array_equal(out, np.arange(15, dtype=np.int64))


def test_uniform_invalid_k_raises():
    y = _qrs_like(50)
    with pytest.raises(ValueError):
        reduce_uniform(y, target_nodes=0)
    with pytest.raises(ValueError):
        reduce_uniform(y, target_nodes=-3)


def test_median_pool_forces_first_and_last():
    y = _qrs_like(70, r_idx=35)
    out = reduce_median_pool(y, target_nodes=30)
    assert out.size == 30
    assert out[0] == 0
    assert out[-1] == 69
    _output_invariants(out, len(y))


def test_median_pool_n_less_than_k_returns_all():
    y = _qrs_like(15)
    out = reduce_median_pool(y, target_nodes=30)
    assert np.array_equal(out, np.arange(15, dtype=np.int64))


def test_median_pool_close_to_amplitude_median():
    """Middle bin should pick the sample whose amplitude is closest to the bin median."""
    y = np.arange(30, dtype=np.float32)
    out = reduce_median_pool(y, target_nodes=10)
    assert 4 in out
    assert 7 in out


def test_pip_anchored_returns_target_nodes_when_n_ge_k():
    y = _qrs_like(100, r_idx=50)
    out = reduce_pip_anchored(y, target_nodes=30, r_peak_local_idx=50)
    assert out.size == 30
    assert {0, 50, 99} <= set(out.tolist())
    _output_invariants(out, len(y))


def test_pip_anchored_n_less_than_k_returns_all():
    y = _qrs_like(15)
    out = reduce_pip_anchored(y, target_nodes=30, r_peak_local_idx=7)
    assert np.array_equal(out, np.arange(15, dtype=np.int64))


def test_pip_anchored_r_peak_at_start_collapses():
    """r_peak coinciding with start does not double-count anchors."""
    y = _qrs_like(50, r_idx=0, amplitude=0.0)
    out = reduce_pip_anchored(y, target_nodes=10, r_peak_local_idx=0)
    assert out.size == 10
    assert 0 in out
    assert 49 in out


def test_pip_anchored_r_peak_at_end_collapses():
    y = _qrs_like(50)
    out = reduce_pip_anchored(y, target_nodes=10, r_peak_local_idx=49)
    assert out.size == 10
    assert 0 in out
    assert 49 in out


def test_pip_anchored_target_le_anchors_returns_anchors():
    y = _qrs_like(100, r_idx=50)
    out = reduce_pip_anchored(y, target_nodes=2, r_peak_local_idx=50)
    assert out.size >= 3
    assert set(out.tolist()) >= {0, 50, 99}


def test_pip_anchored_flat_signal_no_crash():
    """y_max == y_min must not produce NaN / divide-by-zero."""
    y = np.zeros(60, dtype=np.float32)
    out = reduce_pip_anchored(y, target_nodes=15, r_peak_local_idx=30)
    _output_invariants(out, len(y))
    assert 0 in out
    assert 59 in out
    assert 30 in out


def test_pip_anchored_invalid_k_raises():
    y = _qrs_like(50)
    with pytest.raises(ValueError):
        reduce_pip_anchored(y, target_nodes=0, r_peak_local_idx=25)


def test_pip_anchored_picks_high_curvature_first():
    n = 100
    y = np.zeros(n, dtype=np.float32)
    spike = 60
    y[spike] = 10.0
    out = reduce_pip_anchored(y, target_nodes=5, r_peak_local_idx=None)
    assert spike in out


def test_pip_anchored_normalize_axes_changes_priority():
    """Axis normalization changes which chord's deviation wins.

    Anchors 0, 10 (R) and 20. The left chord rises 10 units over 10 samples;
    the right chord is flat at 10. Sample 5 sits 2 below the left chord and
    sample 15 sits 1.2 below the right chord; every other sample is on a chord.
    Raw axes: distances 2/sqrt(2) = 1.41 vs 1.2, so sample 5 wins.
    Normalized axes (x / 20, y / 10): the left chord gets slope 2, so the
    distances are 0.2/sqrt(5) = 0.089 vs 0.12, and sample 15 wins.
    """
    y = np.full(21, 10.0, dtype=np.float32)
    y[:11] = np.arange(11)
    y[5] = 3.0
    y[15] = 8.8
    out_raw = reduce_pip_anchored(
        y, target_nodes=4, r_peak_local_idx=10, normalize_distance_axes=False
    )
    out_norm = reduce_pip_anchored(
        y, target_nodes=4, r_peak_local_idx=10, normalize_distance_axes=True
    )
    assert out_raw.tolist() == [0, 5, 10, 20]
    assert out_norm.tolist() == [0, 10, 15, 20]


def test_pip_anchored_matches_full_scan_reference():
    def reference(y, target_nodes, r_peak_local_idx):
        y_arr = np.asarray(y)
        n = int(y_arr.shape[0])
        anchors = {0, n - 1}
        if r_peak_local_idx is not None and 0 <= int(r_peak_local_idx) < n:
            anchors.add(int(r_peak_local_idx))
        x_norm = np.arange(n, dtype=np.float64) / float(n - 1)
        y64 = y_arr.astype(np.float64, copy=False)
        y_min = float(y64.min())
        y_max = float(y64.max())
        y_range = y_max - y_min
        y_norm = np.zeros(n, dtype=np.float64) if y_range < 1e-12 else (y64 - y_min) / y_range
        selected = set(anchors)

        while len(selected) < target_nodes:
            sel_sorted = sorted(selected)
            best_dist = -1.0
            best_idx = -1
            for si, sj in pairwise(sel_sorted):
                if sj - si < 2:
                    continue
                dx = x_norm[sj] - x_norm[si]
                dy = y_norm[sj] - y_norm[si]
                denom = float(np.hypot(dx, dy))
                if denom < 1e-12:
                    continue
                mid = np.arange(si + 1, sj, dtype=np.int64)
                distances = (
                    np.abs(dx * (y_norm[si] - y_norm[mid]) - (x_norm[si] - x_norm[mid]) * dy)
                    / denom
                )
                j = int(np.argmax(distances))
                d = float(distances[j])
                if d > best_dist:
                    best_dist = d
                    best_idx = int(mid[j])
            if best_idx < 0:
                break
            selected.add(best_idx)
        return np.array(sorted(selected), dtype=np.int64)

    rng = np.random.default_rng(123)
    for n, k, r_idx in ((45, 12, 18), (80, 30, None), (140, 40, 71), (220, 50, 109)):
        y = rng.standard_normal(n).astype(np.float32)
        expected = reference(y, k, r_idx)
        actual = reduce_pip_anchored(y, target_nodes=k, r_peak_local_idx=r_idx)
        assert np.array_equal(actual, expected)


def test_tp_preserves_r_peak():
    n = 100
    y_filtered = np.zeros(n, dtype=np.float32)
    out = reduce_turning_points(y_filtered, r_peak_local_idx=50)
    assert 50 in out


def test_tp_captures_peaks_and_valleys():
    n = 200
    x = np.arange(n, dtype=np.float64)
    y = np.sin(2 * np.pi * x / 50.0).astype(np.float32)
    out = set(reduce_turning_points(y, r_peak_local_idx=50).tolist())
    extrema = [12.5 + 25.0 * k for k in range(8)]
    for center in extrema:
        assert {int(np.floor(center)), int(np.ceil(center))} & out, center


@pytest.mark.parametrize(
    "signal",
    [
        _qrs_like(100, r_idx=50, amplitude=0.05),
        _qrs_like(100, r_idx=50, amplitude=25.0),
        np.linspace(-1.0, 1.0, 100).astype(np.float32),
        np.sin(2 * np.pi * np.arange(100) / 7.0).astype(np.float32),
        np.full(100, 0.3, dtype=np.float32),
    ],
    ids=["tiny-amplitude", "large-amplitude", "monotonic-ramp", "high-frequency", "flat"],
)
def test_tp_output_invariants_hold_across_signal_shapes(signal):
    out = reduce_turning_points(signal, r_peak_local_idx=50)
    _output_invariants(out, len(signal))


def test_tp_flat_signal_returns_at_least_two():
    n = 80
    y = np.zeros(n, dtype=np.float32)
    out = reduce_turning_points(y, r_peak_local_idx=40)
    assert 40 in out
    assert out.size >= 2
    _output_invariants(out, n)


def test_tp_short_signal_returns_valid():
    y = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    out = reduce_turning_points(y, r_peak_local_idx=1)
    _output_invariants(out, len(y))
    assert 1 in out


def test_tp_minimum_two_nodes():
    n = 50
    y = np.linspace(0, 1, n, dtype=np.float32)
    out = reduce_turning_points(y, r_peak_local_idx=25)
    assert out.size >= 2


def test_tp_max_gap_forces_endpoints_and_fills():
    """On a flat signal where turning_points produces only {R-peak, argmin},
    max_gap_samples must force endpoints and fill large gaps."""
    n = 200
    y = np.zeros(n, dtype=np.float32)
    y[100] = 1.0

    out = reduce_turning_points(y, r_peak_local_idx=100, max_gap_samples=32)
    _output_invariants(out, n)

    assert 0 in out
    assert n - 1 in out

    gaps = np.diff(out)
    assert np.all(gaps <= 32), f"gaps exceeding threshold: {gaps[gaps > 32]}"


def test_tp_max_gap_no_extra_nodes_when_dense():
    n = 200
    x = np.arange(n, dtype=np.float64)
    y = np.sin(2 * np.pi * x / 20.0).astype(np.float32)
    r_idx = 50

    baseline = reduce_turning_points(y, r_peak_local_idx=r_idx)
    with_gap = reduce_turning_points(y, r_peak_local_idx=r_idx, max_gap_samples=32)

    added = set(with_gap.tolist()) - set(baseline.tolist())
    assert added <= {0, n - 1}


def test_tp_max_gap_preserves_original_turning_points():
    y = _qrs_like(200, r_idx=100)
    baseline = reduce_turning_points(y, r_peak_local_idx=100)
    with_gap = reduce_turning_points(y, r_peak_local_idx=100, max_gap_samples=16)

    assert set(baseline.tolist()).issubset(set(with_gap.tolist()))


def _reduce_turning_points_reference(
    y_filtered: np.ndarray,
    r_peak_local_idx: int,
    *,
    max_gap_samples: int | None = None,
) -> np.ndarray:
    from itertools import pairwise

    y_filt = np.asarray(y_filtered, dtype=np.float64).ravel()
    n = len(y_filt)

    if n < 3:
        return np.array(sorted({0, n - 1, int(r_peak_local_idx)} & set(range(n))), dtype=np.int64)

    dy = np.diff(y_filt)

    sign_changes = dy[:-1] * dy[1:] < 0
    tp_indices = np.where(sign_changes)[0] + 1

    dy_sign = np.sign(dy)
    for i in range(1, len(dy_sign)):
        if dy_sign[i] == 0:
            dy_sign[i] = dy_sign[i - 1]
    flat_changes = dy_sign[:-1] * dy_sign[1:] < 0
    flat_tp = np.where(flat_changes)[0] + 1

    selected = set(tp_indices.tolist()) | set(flat_tp.tolist())

    r_idx = int(r_peak_local_idx)
    if 0 <= r_idx < n:
        selected.add(r_idx)

    if len(selected) < 2:
        selected.add(int(np.argmax(y_filt)))
        selected.add(int(np.argmin(y_filt)))
    if len(selected) < 2:
        candidates = {0, n - 1} - selected
        if candidates:
            selected.add(candidates.pop())
        elif 0 not in selected:
            selected.add(0)
        else:
            selected.add(n - 1)

    if max_gap_samples is not None:
        selected.add(0)
        selected.add(n - 1)
        sorted_idx = sorted(selected)
        for lo, hi in pairwise(sorted_idx):
            gap = hi - lo
            if gap > max_gap_samples:
                n_inserts = (gap - 1) // max_gap_samples
                step = gap / (n_inserts + 1)
                for j in range(1, n_inserts + 1):
                    selected.add(round(lo + j * step))

    return np.array(sorted(selected), dtype=np.int64)


def _make_plateau_signal(rng: np.random.Generator, n: int) -> np.ndarray:
    y = rng.standard_normal(n).astype(np.float64)
    return np.round(y, 1).astype(np.float32)


@pytest.mark.parametrize("max_gap", [None, 1, 5, 20])
def test_tp_vectorized_matches_reference_randomized(max_gap: int | None) -> None:
    rng = np.random.default_rng(seed=2024_06_10)
    failures: list[str] = []

    for n in range(6):
        for r_idx in range(max(n, 1)):
            y = np.zeros(n, dtype=np.float32)
            expected = _reduce_turning_points_reference(y, r_idx, max_gap_samples=max_gap)
            actual = reduce_turning_points(y, r_idx, max_gap_samples=max_gap)
            if not np.array_equal(actual, expected):
                failures.append(
                    f"short n={n} r={r_idx}: expected={expected.tolist()} got={actual.tolist()}"
                )

    for n in (10, 50, 100):
        r_idx = n // 2
        y = np.full(n, 3.14, dtype=np.float32)
        expected = _reduce_turning_points_reference(y, r_idx, max_gap_samples=max_gap)
        actual = reduce_turning_points(y, r_idx, max_gap_samples=max_gap)
        if not np.array_equal(actual, expected):
            failures.append(f"constant n={n}: expected={expected.tolist()} got={actual.tolist()}")

    for _ in range(200):
        n = int(rng.integers(10, 300))
        y = _make_plateau_signal(rng, n)
        r_idx = int(rng.integers(0, n))
        expected = _reduce_turning_points_reference(y, r_idx, max_gap_samples=max_gap)
        actual = reduce_turning_points(y, r_idx, max_gap_samples=max_gap)
        if not np.array_equal(actual, expected):
            failures.append(
                f"plateau n={n} r={r_idx}: expected={expected[:5].tolist()}... "
                f"got={actual[:5].tolist()}..."
            )

    for _ in range(50):
        n = int(rng.integers(10, 200))
        y = np.zeros(n, dtype=np.float32)
        flat_len = int(rng.integers(1, max(2, n // 3)))
        spike = min(flat_len + 1, n - 1)
        y[spike] = float(rng.uniform(0.5, 2.0))
        r_idx = int(rng.integers(0, n))
        expected = _reduce_turning_points_reference(y, r_idx, max_gap_samples=max_gap)
        actual = reduce_turning_points(y, r_idx, max_gap_samples=max_gap)
        if not np.array_equal(actual, expected):
            failures.append(
                f"leading-flat n={n} flat={flat_len} r={r_idx}: "
                f"expected={expected[:5].tolist()}... got={actual[:5].tolist()}..."
            )

    for _ in range(50):
        n = int(rng.integers(5, 150))
        y = _make_plateau_signal(rng, n)
        for r_idx in (0, n - 1):
            expected = _reduce_turning_points_reference(y, r_idx, max_gap_samples=max_gap)
            actual = reduce_turning_points(y, r_idx, max_gap_samples=max_gap)
            if not np.array_equal(actual, expected):
                failures.append(
                    f"boundary r_idx={r_idx} n={n}: "
                    f"expected={expected[:5].tolist()}... got={actual[:5].tolist()}..."
                )

    assert not failures, "\n".join(failures)
