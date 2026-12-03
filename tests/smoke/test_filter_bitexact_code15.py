from __future__ import annotations

import h5py
import numpy as np
import pytest

from config.models import SignalFilterConfig
from dataset.loaders import prepare_exam_sample
from dataset.loaders.code15 import Code15Loader

pytestmark = pytest.mark.smoke

N_EXAMS = 16


def _decode_id(value) -> str:
    return value.decode("utf-8") if isinstance(value, bytes) else str(value)


def test_filtering_loader_reproduces_offline_filtered_pack(ecg_datasets_root):
    raw_path = ecg_datasets_root / "code15" / "code15_raw.hdf5"
    filtered_path = ecg_datasets_root / "code15" / "code15_filtered.hdf5"
    for path in (raw_path, filtered_path):
        if not path.exists():
            pytest.skip(f"code15 pack not found: {path}")

    raw_loader = Code15Loader(
        hdf5_path=raw_path,
        dataset_source="code15",
        sampling_rate=400,
        limit_exams=N_EXAMS,
    )
    sf = SignalFilterConfig(highpass_hz=0.5, lowpass_hz=40.0, order=4)
    loader = (prepare_exam_sample(s, signal_filter=sf) for s in raw_loader)

    with h5py.File(filtered_path, "r") as f:
        signal_key = "tracings" if "tracings" in f else "signal"
        index_by_exam = {_decode_id(eid): i for i, eid in enumerate(f["exam_id"][:])}
        signal_ds = f[signal_key]

        n_compared = 0
        for sample in loader:
            idx = index_by_exam.get(sample.exam_id)
            assert idx is not None, f"exam {sample.exam_id} missing from filtered pack"
            expected = np.asarray(signal_ds[idx], dtype=np.float32).T
            np.testing.assert_array_equal(
                sample.signal,
                expected,
                err_msg=f"in-pipeline filter diverges from offline pack at exam {sample.exam_id}",
            )
            n_compared += 1

    assert n_compared == N_EXAMS
