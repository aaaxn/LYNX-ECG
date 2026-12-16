from __future__ import annotations

from itertools import pairwise

import h5py
import numpy as np
import pytest
from scipy.signal import sosfiltfilt

from dataset.filtering import build_bandpass_sos, sosfiltfilt_rows
from dataset.hdf5_writer import BULK_CHUNK_ROWS, BulkColumn, encode_chunks, next_carry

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


@pytest.mark.parametrize(
    ("shape", "axis", "dtype"),
    [((0,), 0, np.uint16), ((0,), 0, np.int16)],
)
def test_bulk_column_stores_the_chunks_h5py_stores(tmp_path, shape, axis, dtype):
    rng = np.random.default_rng(2)
    n_rows = 3 * BULK_CHUNK_ROWS + 1234
    full_shape = list(shape)
    full_shape[axis] = n_rows
    itemsize = np.dtype(dtype).itemsize
    data = rng.integers(0, 256, size=(*full_shape, itemsize), dtype=np.uint8).view(dtype)[..., 0]
    data[BULK_CHUNK_ROWS : 2 * BULK_CHUNK_ROWS] = 0
    chunk_shape = (BULK_CHUNK_ROWS,)
    kwargs = {
        "dtype": dtype,
        "chunks": chunk_shape,
        "maxshape": (None,),
        "compression": "lzf",
        "shuffle": True,
    }

    with h5py.File(tmp_path / "f.h5", "w") as f:
        native = f.create_dataset("native", data=data, **kwargs)
        direct = f.create_dataset("direct", shape=shape, **kwargs)
        column = BulkColumn(direct, axis, "lzf")
        cuts = [0, 17, BULK_CHUNK_ROWS - 3, 2 * BULK_CHUNK_ROWS + 5, n_rows]
        for lo, hi in pairwise(cuts):
            rows = data[lo:hi]
            joined = np.concatenate([column.carry, rows], axis)
            n_full = joined.shape[axis] // BULK_CHUNK_ROWS * BULK_CHUNK_ROWS
            column.n_rows += rows.shape[axis]
            column.write(*encode_chunks(joined[:n_full], axis=axis, compression="lzf"))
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
    assert masks == {0, 0b10}
