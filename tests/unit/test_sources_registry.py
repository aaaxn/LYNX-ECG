from __future__ import annotations

import pytest

from dataset.sources import (
    get_datasets_root,
    get_source_variant,
    resolve_metadata_dir,
    resolve_source_path,
    validate_source_variant,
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


def test_unknown_variant_raises():
    with pytest.raises(ValueError, match="Unknown source_variant"):
        get_source_variant("ptbxl", "999hz")


def test_unknown_source_raises():
    with pytest.raises(ValueError, match="Unknown dataset_source"):
        get_source_variant("mimic", "100hz")


def test_validate_mismatch_raises():
    with pytest.raises(ValueError, match="implies sampling_rate=500"):
        validate_source_variant("ptbxl", "500hz", 100)


def test_resolve_source_path_under_root(monkeypatch, tmp_path):
    monkeypatch.setenv("ECG_DATASETS_ROOT", str(tmp_path))
    p = resolve_source_path("code15", "filtered_400hz")
    assert p == tmp_path / "code15" / "code15_filtered.hdf5"


def test_resolve_metadata_dir_ptbxl(monkeypatch, tmp_path):
    monkeypatch.setenv("ECG_DATASETS_ROOT", str(tmp_path))
    p = resolve_metadata_dir("ptbxl", "500hz")
    assert p == tmp_path / "ptbxl/physionet.org/files/ptb-xl/1.0.3"


def test_resolve_metadata_dir_code15_is_parent(monkeypatch, tmp_path):
    monkeypatch.setenv("ECG_DATASETS_ROOT", str(tmp_path))
    p = resolve_metadata_dir("code15", "filtered_400hz")
    assert p == tmp_path / "code15"


def test_resolve_metadata_dir_code100_is_dataset_dir(monkeypatch, tmp_path):
    monkeypatch.setenv("ECG_DATASETS_ROOT", str(tmp_path))
    p = resolve_metadata_dir("code100", "wfdb_300hz")
    assert p == tmp_path / "code100"
