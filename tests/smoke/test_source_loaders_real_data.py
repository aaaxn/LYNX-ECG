from __future__ import annotations

import pytest

from lynx_ecg.data.sources import get_loader

pytestmark = pytest.mark.smoke


@pytest.mark.parametrize(
    ("source", "variant", "rel", "fs", "tax", "n_cls"),
    [
        (
            "ptbxl",
            "500hz",
            "ptbxl/physionet.org/files/ptb-xl/1.0.3",
            500,
            "ptbxl_superclass_v1.0.3",
            5,
        ),
        ("code15", "filtered_400hz", "code15/code15_filtered.hdf5", 400, "code15_6class", 6),
        ("codetest", "raw_400hz", "code15/codetest_raw.hdf5", 400, "codetest_6class", 6),
    ],
)
def test_loader_yields_exam_sample(ecg_datasets_root, source, variant, rel, fs, tax, n_cls):
    if not (ecg_datasets_root / rel).exists():
        pytest.skip(f"missing: {ecg_datasets_root / rel}")
    s = next(iter(get_loader(source, variant, limit_exams=1)))
    assert s.signal.ndim == 2 and s.signal.shape[0] in (8, 12) and s.sampling_rate == fs
    assert s.label_taxonomy == tax and len(s.label_names) == n_cls == s.labels.shape[0]
