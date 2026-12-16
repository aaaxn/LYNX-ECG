from __future__ import annotations

import numpy as np
import pytest

from dataset.kernels import turning_points
from dataset.reducers import (
    reduce_uniform,
)

pytestmark = pytest.mark.unit


def reduce_turning_points(
    y: np.ndarray, r_peak_local_idx: int, *, max_gap_samples: int | None = None
) -> np.ndarray:
    y_filt = np.ascontiguousarray(np.asarray(y, dtype=np.float64).ravel())
    return turning_points(
        y_filt, int(r_peak_local_idx), -1 if max_gap_samples is None else int(max_gap_samples)
    )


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


def test_uniform_n_greater_than_k_returns_k():
    y = _qrs_like(70)
    out = reduce_uniform(y, target_nodes=30)
    assert out.size == 30
    assert out[0] == 0
    assert out[-1] == 69
    _output_invariants(out, len(y))


def test_uniform_round_not_floor():
    y = np.zeros(10, dtype=np.float32)
    out = reduce_uniform(y, target_nodes=4)
    assert np.array_equal(out, np.array([0, 3, 6, 9], dtype=np.int64))


def test_uniform_n_less_than_k_returns_all():
    y = _qrs_like(15)
    out = reduce_uniform(y, target_nodes=30)
    assert np.array_equal(out, np.arange(15, dtype=np.int64))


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


@pytest.mark.parametrize("max_gap", [None, 1, 20])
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
