from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import wfdb

from dataset.labels import LabelContractError
from dataset.loaders import CODE_6CLASS_LABEL_NAMES
from dataset.loaders.code100 import (
    CODE100_LABEL_TAXONOMY,
    TWELVE_LEAD_ORDER,
    Code100Loader,
    derive_twelve_lead,
    read_wfdb_header,
    read_wfdb_signal,
    shard_dir_name,
    write_pack,
)

_LEADS = ["DI", "DII", "V1", "V2", "V3", "V4", "V5", "V6"]
_N_SAMPLES = 100


def _write_record(root, exam_id: int, fs: int, lead_names=_LEADS) -> None:
    shard = root / shard_dir_name(exam_id)
    shard.mkdir(parents=True, exist_ok=True)
    t = np.linspace(0.0, 1.0, _N_SAMPLES, dtype=np.float64)
    signal = np.stack([0.5 * np.sin(2.0 * np.pi * (k + 1) * t) for k in range(8)], axis=1)
    wfdb.wrsamp(
        f"TNMG{exam_id}_N1",
        fs=fs,
        units=["mV"] * 8,
        sig_name=list(lead_names),
        p_signal=signal,
        write_dir=str(shard),
    )


@pytest.fixture
def code100_root(tmp_path):
    _write_record(tmp_path, exam_id=1, fs=300)
    _write_record(tmp_path, exam_id=2, fs=600)
    header = "id_exam,id_patient," + ",".join(CODE_6CLASS_LABEL_NAMES)
    (tmp_path / "annotations.csv").write_text(
        "\n".join([header, "1,1001,1,0,0,0,0,0", "2,1002,0,1,0,0,0,0", "3,1003,0,0,1,0,0,0"]) + "\n"
    )
    return tmp_path


@pytest.mark.unit
def test_derive_twelve_lead_by_name_and_shard_names() -> None:
    di, dii = np.array([1.0, 2.0, 3.0], np.float32), np.array([4.0, 5.0, 6.0], np.float32)
    rows = {
        "V1": np.full(3, 10.0, np.float32),
        "V2": np.full(3, 11.0, np.float32),
        "DI": di,
        "V3": np.full(3, 12.0, np.float32),
        "V4": np.full(3, 13.0, np.float32),
        "DII": dii,
        "V5": np.full(3, 14.0, np.float32),
        "V6": np.full(3, 15.0, np.float32),
    }
    out = derive_twelve_lead(np.vstack(list(rows.values())), list(rows))
    assert TWELVE_LEAD_ORDER[2] == "DIII"
    np.testing.assert_allclose(out[0], di)
    np.testing.assert_allclose(out[1], dii)
    np.testing.assert_allclose(out[2], dii - di)
    np.testing.assert_allclose(out[3], -(di + dii) / 2.0)
    np.testing.assert_allclose(out[4], di - dii / 2.0)
    np.testing.assert_allclose(out[5], dii - di / 2.0)
    np.testing.assert_allclose(out[6], rows["V1"])
    assert shard_dir_name(0) == "S0000000" and shard_dir_name(129_999) == "S0120000"


@pytest.mark.integration
def test_code100_rate_filtering_limit_and_mixed_rate(code100_root) -> None:
    s300 = list(Code100Loader(root_dir=code100_root, sampling_rate=300))
    assert len(s300) == 1 and s300[0].exam_id == "1" and s300[0].signal.shape == (12, _N_SAMPLES)
    assert (
        s300[0].label_names == CODE_6CLASS_LABEL_NAMES
        and s300[0].label_taxonomy == CODE100_LABEL_TAXONOMY
    )
    assert [s.exam_id for s in Code100Loader(root_dir=code100_root, sampling_rate=600)] == ["2"]
    assert [
        (s.exam_id, s.sampling_rate)
        for s in Code100Loader(root_dir=code100_root, sampling_rate=None)
    ] == [("1", 300), ("2", 600)]
    lim = Code100Loader(root_dir=code100_root, sampling_rate=300, limit_exams=1)
    assert len(lim) == 1 and [s.exam_id for s in lim] == ["1"]


@pytest.mark.integration
@pytest.mark.parametrize("sampling_rate", [None, 300])
def test_packed_source_matches_wfdb_and_rejects_incomplete_pack(
    code100_root, sampling_rate
) -> None:
    _write_record(
        code100_root, exam_id=4, fs=300, lead_names=["DI", "XX", "V1", "V2", "V3", "V4", "V5", "V6"]
    )
    with (code100_root / "annotations.csv").open("a") as f:
        f.write("4,1004,0,0,0,0,0,1\n")
    write_pack(code100_root, [1, 2, 3, 4], code100_root / "pack")
    raw = Code100Loader(root_dir=code100_root, sampling_rate=sampling_rate).scan().load()
    packed = (
        Code100Loader(
            root_dir=code100_root, sampling_rate=sampling_rate, packed_dir=code100_root / "pack"
        )
        .scan()
        .load()
    )
    assert [s.exam_id for s in packed] == [s.exam_id for s in raw]
    for a, b in zip(raw, packed, strict=True):
        np.testing.assert_array_equal(a.labels, b.labels)
        np.testing.assert_array_equal(a.signal.view(np.uint32), b.signal.view(np.uint32))

    if sampling_rate is None:
        write_pack(code100_root, [1, 3], code100_root / "incomplete_pack")
        with pytest.raises(ValueError, match="exam 2 has a WFDB record"):
            Code100Loader(
                root_dir=code100_root,
                sampling_rate=None,
                packed_dir=code100_root / "incomplete_pack",
            ).scan()


@pytest.mark.integration
def test_annotation_boolean_parsing_and_non_binary_rejection(code100_root, monkeypatch) -> None:
    header = "id_exam,id_patient," + ",".join(CODE_6CLASS_LABEL_NAMES)
    ann_path = code100_root / "annotations.csv"
    ann_path.write_text(f"{header}\n1,1001,True,0,1,False,0,1\n")
    s = next(iter(Code100Loader(root_dir=code100_root, sampling_rate=300)))
    np.testing.assert_array_equal(s.labels, np.array([1, 0, 1, 0, 0, 1], dtype=np.uint8))

    df = pd.read_csv(ann_path)
    col = CODE_6CLASS_LABEL_NAMES[0]
    df[col] = df[col].astype(float)
    df.loc[0, col] = 0.5
    df.to_csv(ann_path, index=False)
    monkeypatch.setattr(wfdb, "rdrecord", lambda _p: pytest.fail("record was read"))
    with pytest.raises(LabelContractError, match=r"CODE-100 annotations.*binary"):
        next(iter(Code100Loader(root_dir=code100_root, sampling_rate=300)))


@pytest.mark.unit
@pytest.mark.parametrize("fmt", ["16", "32"])
def test_wfdb_reader_is_bitwise_wfdb_rdrecord(tmp_path, fmt) -> None:
    rng = np.random.default_rng(int(fmt))
    for i in range(10):
        n = int(rng.integers(50, 2000))
        sig = rng.standard_normal((n, 8)) * rng.uniform(0.01, 5.0)
        sig[rng.integers(0, n, 3), rng.integers(0, 8, 3)] = np.nan
        wfdb.wrsamp(
            f"R{i}",
            fs=300 * (1 + i % 2),
            units=["mV"] * 8,
            sig_name=_LEADS,
            p_signal=sig,
            fmt=[fmt] * 8,
            write_dir=str(tmp_path),
        )
        path = tmp_path / f"R{i}"
        expected = np.asarray(wfdb.rdrecord(str(path)).p_signal, dtype=np.float32).T
        got = read_wfdb_signal(path, read_wfdb_header(path))
        assert np.isnan(got).any()
        np.testing.assert_array_equal(got.view(np.uint32), expected.view(np.uint32))
