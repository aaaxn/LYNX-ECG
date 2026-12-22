from __future__ import annotations

import h5py
import numpy as np
import pytest

from lynx_ecg.data.filtering import apply_bandpass, build_bandpass_sos
from lynx_ecg.data.schema import decode_vlen_str
from lynx_ecg.data.sources.code15 import Code15Loader

pytestmark = pytest.mark.smoke


def test_filtering_loader_reproduces_offline_filtered_pack(ecg_datasets_root):
    raw_p = ecg_datasets_root / "code15/code15_raw.hdf5"
    filt_p = ecg_datasets_root / "code15/code15_filtered.hdf5"
    if not raw_p.exists() or not filt_p.exists():
        pytest.skip("code15 raw/filtered packs not found")
    sos = build_bandpass_sos(sampling_rate=400, highpass_hz=0.5, lowpass_hz=40.0, order=4)
    with h5py.File(filt_p, "r") as f:
        key = "tracings" if "tracings" in f else "signal"
        idx_by_id = {decode_vlen_str(e): i for i, e in enumerate(f["exam_id"][:])}
        loaded = list(Code15Loader(raw_p, "code15", 400, limit_exams=16))
        for s in loaded:
            exp = np.asarray(f[key][idx_by_id[s.exam_id]], np.float32).T
            np.testing.assert_array_equal(apply_bandpass(s.signal, sos=sos), exp)
    assert len(loaded) == 16
