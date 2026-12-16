from __future__ import annotations

import pytest

from dataset.sources import (
    get_datasets_root,
    get_source_variant,
)

pytestmark = pytest.mark.unit


def test_unset_root_raises(monkeypatch):
    monkeypatch.delenv("ECG_DATASETS_ROOT", raising=False)
    with pytest.raises(RuntimeError, match="ECG_DATASETS_ROOT"):
        get_datasets_root()


@pytest.mark.parametrize(
    ("source", "variant", "sampling_rate", "path_suffix"),
    [
        ("ptbxl", "500hz", 500, "records500"),
        ("code15", "filtered_400hz", 400, "code15_filtered.hdf5"),
        ("codetest", "raw_400hz", 400, "codetest_raw.hdf5"),
        ("code100", "wfdb", None, "code100"),
        ("code100", "wfdb_300hz", 300, "code100"),
    ],
)
def test_lookup_known_variant(
    source: str, variant: str, sampling_rate: int | None, path_suffix: str
):
    sv = get_source_variant(source, variant)
    assert sv.sampling_rate == sampling_rate
    assert sv.relative_path.endswith(path_suffix)
