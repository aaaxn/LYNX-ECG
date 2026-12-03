from __future__ import annotations

import pytest

from dataset.loaders import get_loader

pytestmark = pytest.mark.smoke


@pytest.mark.parametrize(
    ("source", "variant", "relative_path", "sampling_rate", "taxonomy", "n_labels"),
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
def test_loader_yields_exam_sample(
    ecg_datasets_root, source, variant, relative_path, sampling_rate, taxonomy, n_labels
):
    if not (ecg_datasets_root / relative_path).exists():
        pytest.skip(f"required file/dir missing: {ecg_datasets_root / relative_path}")
    sample = next(iter(get_loader(source, variant, limit_exams=1)))
    assert sample.signal.ndim == 2
    assert sample.signal.shape[0] in (8, 12)
    assert sample.sampling_rate == sampling_rate
    assert sample.label_taxonomy == taxonomy
    assert len(sample.label_names) == n_labels == sample.labels.shape[0]
