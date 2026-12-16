from __future__ import annotations

import warnings
from itertools import pairwise

import h5py
import numpy as np
import pytest
from scipy.signal import sosfiltfilt

from dataset.filtering import build_bandpass_sos, sosfiltfilt_rows
from dataset.hdf5_writer import BULK_CHUNK_ROWS, BulkColumn, encode_chunks, next_carry
from dataset.rpeaks import _neurokit_peaks

pytestmark = pytest.mark.unit


def _bits(a: np.ndarray) -> np.ndarray:
    return a.view(f"u{a.dtype.itemsize}")


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_sosfiltfilt_rows_is_bitwise_scipy(dtype):
    rng = np.random.default_rng(0)
    for fs, n in ((300, 3000), (400, 4096), (500, 5000), (300, 40)):
        sos = build_bandpass_sos(sampling_rate=fs, highpass_hz=0.5, lowpass_hz=40.0, order=4)
        x = (rng.standard_normal((12, n)) * rng.uniform(0.01, 5.0)).astype(dtype)
        expected = sosfiltfilt(sos, x, axis=1)
        got = sosfiltfilt_rows(sos, x)
        assert got.dtype == expected.dtype
        np.testing.assert_array_equal(_bits(got), _bits(np.ascontiguousarray(expected)))


def test_neurokit_peaks_is_bitwise_neurokit2():
    import neurokit2 as nk

    rng = np.random.default_rng(1)
    cases = 0
    for fs in (300, 400, 500):
        for seed in range(6):
            ecg = nk.ecg_simulate(
                duration=10, sampling_rate=fs, heart_rate=50 + 15 * seed, random_state=seed
            )
            signal = (ecg + rng.standard_normal(ecg.size) * 0.05 * seed).astype(np.float32)
            pos, neg = _neurokit_peaks(signal, fs)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                for got, s in ((pos, signal), (neg, -signal)):
                    info = nk.ecg_findpeaks(s, sampling_rate=fs, method="neurokit")
                    np.testing.assert_array_equal(got, np.asarray(info["ECG_R_Peaks"], np.int64))
            cases += 1
    assert cases == 18


@pytest.mark.parametrize(
    ("shape", "axis", "dtype"),
    [((0,), 0, np.float32), ((0, 2), 0, np.float32), ((0,), 0, np.int64), ((2, 0), 1, np.int16)],
)
def test_bulk_column_stores_the_chunks_h5py_stores(tmp_path, shape, axis, dtype):
    rng = np.random.default_rng(2)
    n_rows = 3 * BULK_CHUNK_ROWS + 1234
    full_shape = list(shape)
    full_shape[axis] = n_rows
    itemsize = np.dtype(dtype).itemsize
    data = rng.integers(0, 256, size=(*full_shape, itemsize), dtype=np.uint8).view(dtype)[..., 0]
    zeros = (slice(None),) * axis + (slice(BULK_CHUNK_ROWS, 2 * BULK_CHUNK_ROWS),)
    data[zeros] = 0
    chunk_shape = list(shape)
    chunk_shape[axis] = BULK_CHUNK_ROWS
    maxshape = list(shape)
    maxshape[axis] = None
    kwargs = {"dtype": dtype, "chunks": tuple(chunk_shape), "maxshape": tuple(maxshape)}
    kwargs |= {"compression": "lzf", "shuffle": True}

    with h5py.File(tmp_path / "f.h5", "w") as f:
        native = f.create_dataset("native", data=data, **kwargs)
        direct = f.create_dataset("direct", shape=shape, **kwargs)
        column = BulkColumn(direct, axis, "lzf")
        cuts = [0, 17, BULK_CHUNK_ROWS - 3, 2 * BULK_CHUNK_ROWS + 5, n_rows]
        for lo, hi in pairwise(cuts):
            rows = data[(slice(None),) * axis + (slice(lo, hi),)]
            joined = np.concatenate([column.carry, rows], axis)
            n_full = joined.shape[axis] // BULK_CHUNK_ROWS * BULK_CHUNK_ROWS
            column.n_rows += rows.shape[axis]
            column.write(
                *encode_chunks(
                    joined[(slice(None),) * axis + (slice(0, n_full),)],
                    axis=axis,
                    compression="lzf",
                )
            )
            column.carry = next_carry(column.carry, rows, axis)
        column.flush()

        np.testing.assert_array_equal(_bits(direct[...]), _bits(data))
        masks = set()
        for i in range(native.id.get_num_chunks()):
            info = native.id.get_chunk_info(i)
            assert direct.id.read_direct_chunk(info.chunk_offset) == native.id.read_direct_chunk(
                info.chunk_offset
            )
            masks.add(info.filter_mask)
    assert masks == {0, 0b10}, "the data must hit both the LZF and the stored-raw path"
