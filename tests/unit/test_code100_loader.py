from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import wfdb

from lynx_ecg.data.sources import CODE_6CLASS_LABEL_NAMES
from lynx_ecg.data.sources.code100 import (
    CODE100_LABEL_TAXONOMY,
    Code100Loader,
    derive_twelve_lead,
    read_wfdb_record,
    shard_dir_name,
    write_pack,
)

_LEADS = ["DI", "DII", "V1", "V2", "V3", "V4", "V5", "V6"]


def _write_rec(root, eid: int, fs: int, leads=_LEADS) -> None:
    shard = root / shard_dir_name(eid)
    shard.mkdir(parents=True, exist_ok=True)
    t = np.linspace(0.0, 1.0, 100)
    sig = np.stack([0.5 * np.sin(2.0 * np.pi * (k + 1) * t) for k in range(8)], axis=1)
    wfdb.wrsamp(
        f"TNMG{eid}_N1",
        fs=fs,
        units=["mV"] * 8,
        sig_name=list(leads),
        p_signal=sig,
        write_dir=str(shard),
    )


@pytest.mark.unit
def test_derive_twelve_lead_and_wfdb_reader_oracle(tmp_path) -> None:
    di, dii = np.array([1.0, 2.0, 3.0], np.float32), np.array([4.0, 5.0, 6.0], np.float32)
    rows = {
        "V1": np.full(3, 10.0, np.float32),
        "DI": di,
        "DII": dii,
        **{f"V{k}": np.full(3, float(k), np.float32) for k in range(2, 7)},
    }
    out = derive_twelve_lead(np.vstack(list(rows.values())), list(rows))
    np.testing.assert_allclose(
        out[:6], [di, dii, dii - di, -(di + dii) / 2, di - dii / 2, dii - di / 2]
    )
    assert shard_dir_name(0) == "S0000000" and shard_dir_name(129_999) == "S0120000"

    rng = np.random.default_rng(7)
    for fmt in ("16", "32"):
        sig = rng.standard_normal((250, 8)) * 2.0
        sig[[1, 20, 99], [0, 3, 7]] = np.nan
        wfdb.wrsamp(
            f"R{fmt}",
            fs=300,
            units=["mV"] * 8,
            sig_name=_LEADS,
            p_signal=sig,
            fmt=[fmt] * 8,
            write_dir=str(tmp_path),
        )
        p = tmp_path / f"R{fmt}"
        exp = np.asarray(wfdb.rdrecord(str(p)).p_signal, dtype=np.float32).T
        _, got = read_wfdb_record(p)
        assert np.isnan(got).any()
        np.testing.assert_array_equal(got.view(np.uint32), exp.view(np.uint32))


@pytest.mark.integration
def test_code100_rate_pack_and_label_contracts(tmp_path, monkeypatch) -> None:
    _write_rec(tmp_path, 1, 300)
    _write_rec(tmp_path, 2, 600)
    _write_rec(tmp_path, 4, 300, leads=["DI", "XX", "V1", "V2", "V3", "V4", "V5", "V6"])
    hdr = "id_exam,id_patient," + ",".join(CODE_6CLASS_LABEL_NAMES)
    ann = tmp_path / "annotations.csv"
    ann.write_text(
        f"{hdr}\n1,1001,1,0,0,0,0,0\n2,1002,0,1,0,0,0,0\n3,1003,0,0,1,0,0,0\n4,1004,0,0,0,0,0,1\n"
    )
    s300 = Code100Loader(tmp_path, 300).scan().load()
    assert (
        len(s300) == 1
        and s300[0].exam_id == "1"
        and s300[0].label_taxonomy == CODE100_LABEL_TAXONOMY
    )
    assert [(s.exam_id, s.sampling_rate) for s in Code100Loader(tmp_path, None).scan().load()] == [
        ("1", 300),
        ("2", 600),
    ]
    assert len(Code100Loader(tmp_path, 300, limit_exams=1).scan()) == 1

    write_pack(tmp_path, [1, 2, 3, 4], tmp_path / "pack")
    for rate in (None, 300):
        raw = Code100Loader(tmp_path, rate).scan().load()
        packed = Code100Loader(tmp_path, rate, packed_dir=tmp_path / "pack").scan().load()
        assert [s.exam_id for s in packed] == [s.exam_id for s in raw]
        for a, b in zip(raw, packed, strict=True):
            np.testing.assert_array_equal(a.signal.view(np.uint32), b.signal.view(np.uint32))

    write_pack(tmp_path, [1, 3], tmp_path / "partial")
    with pytest.raises(ValueError, match="exam 2 has a WFDB record"):
        Code100Loader(tmp_path, None, packed_dir=tmp_path / "partial").scan()

    df = pd.read_csv(ann)
    c0 = CODE_6CLASS_LABEL_NAMES[0]
    df[c0] = df[c0].astype(float)
    df.loc[0, c0] = 0.5
    df.to_csv(ann, index=False)
    monkeypatch.setattr(wfdb, "rdrecord", lambda _p: pytest.fail("record read"))
    with pytest.raises(ValueError, match=r"CODE-100 annotations.*binary"):
        Code100Loader(tmp_path, 300).scan()
