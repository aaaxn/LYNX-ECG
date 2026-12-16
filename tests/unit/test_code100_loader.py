from __future__ import annotations

import numpy as np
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


def _stored8(di, dii):
    di = np.asarray(di, dtype=np.float32)
    dii = np.asarray(dii, dtype=np.float32)
    v = np.stack([np.full_like(di, 10.0 + k) for k in range(6)])
    return np.vstack([di[None], dii[None], v]), di, dii


@pytest.mark.unit
def test_derive_passes_precordial_leads_through():
    sig8, _, _ = _stored8([1.0, 2.0, 3.0], [4.0, 5.0, 6.0])
    out = derive_twelve_lead(sig8, _LEADS)
    np.testing.assert_allclose(out[6:12], sig8[2:8])


@pytest.mark.unit
def test_derive_matches_leads_by_name_not_position():
    di = np.asarray([1.0, 2.0, 3.0], dtype=np.float32)
    dii = np.asarray([4.0, 5.0, 6.0], dtype=np.float32)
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
    scrambled_names = list(rows.keys())
    scrambled_signal = np.vstack([rows[n] for n in scrambled_names])

    out = derive_twelve_lead(scrambled_signal, scrambled_names)
    assert TWELVE_LEAD_ORDER[2] == "DIII"
    np.testing.assert_allclose(out[0], di)
    np.testing.assert_allclose(out[1], dii)
    np.testing.assert_allclose(out[2], dii - di)
    np.testing.assert_allclose(out[6], rows["V1"])


@pytest.mark.unit
@pytest.mark.parametrize(
    "exam_id,expected",
    [
        (0, "S0000000"),
        (9_999, "S0000000"),
        (10_000, "S0010000"),
        (129_999, "S0120000"),
        (1_325_424, "S1320000"),
    ],
)
def test_shard_dir_name(exam_id: int, expected: str) -> None:
    assert shard_dir_name(exam_id) == expected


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
    rows = [
        "1,1001,1,0,0,0,0,0",
        "2,1002,0,1,0,0,0,0",
        "3,1003,0,0,1,0,0,0",
    ]
    (tmp_path / "annotations.csv").write_text("\n".join([header, *rows]) + "\n")
    return tmp_path


@pytest.mark.integration
def test_keeps_only_configured_rate_300(code100_root) -> None:
    loader = Code100Loader(root_dir=code100_root, sampling_rate=300)
    samples = list(loader)

    assert len(samples) == 1
    sample = samples[0]
    assert sample.exam_id == "1"
    assert sample.sampling_rate == 300
    assert sample.signal.shape == (12, _N_SAMPLES)
    assert sample.label_names == CODE_6CLASS_LABEL_NAMES
    assert sample.label_taxonomy == CODE100_LABEL_TAXONOMY
    assert sample.labels[0] == 1
    assert sample.labels.sum() == 1
    di, dii = sample.signal[0], sample.signal[1]
    np.testing.assert_allclose(sample.signal[2], dii - di, atol=1e-5)
    np.testing.assert_allclose(sample.signal[3], -(di + dii) / 2.0, atol=1e-5)
    np.testing.assert_allclose(sample.signal[4], di - dii / 2.0, atol=1e-5)
    np.testing.assert_allclose(sample.signal[5], dii - di / 2.0, atol=1e-5)


@pytest.mark.integration
def test_rate_threshold_is_config_driven(code100_root) -> None:
    loader = Code100Loader(root_dir=code100_root, sampling_rate=600)
    samples = list(loader)
    assert len(samples) == 1
    assert samples[0].exam_id == "2"
    assert samples[0].sampling_rate == 600
    assert samples[0].labels[1] == 1


@pytest.mark.integration
def test_mixed_rate_loader_yields_every_record_at_its_native_rate(code100_root) -> None:
    loader = Code100Loader(root_dir=code100_root, sampling_rate=None)
    samples = list(loader)
    assert [(s.exam_id, s.sampling_rate) for s in samples] == [("1", 300), ("2", 600)]


@pytest.mark.integration
@pytest.mark.parametrize("sampling_rate", [None, 300])
def test_packed_source_yields_the_wfdb_samples(code100_root, sampling_rate) -> None:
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
    assert len(raw) == (2 if sampling_rate is None else 1)
    for a, b in zip(raw, packed, strict=True):
        assert (a.patient_id, a.sampling_rate) == (b.patient_id, b.sampling_rate)
        np.testing.assert_array_equal(a.labels, b.labels)
        np.testing.assert_array_equal(a.signal.view(np.uint32), b.signal.view(np.uint32))


@pytest.mark.integration
def test_packed_source_refuses_a_pack_without_an_annotated_record(code100_root) -> None:
    write_pack(code100_root, [1, 3], code100_root / "pack")
    loader = Code100Loader(
        root_dir=code100_root, sampling_rate=None, packed_dir=code100_root / "pack"
    )

    with pytest.raises(ValueError, match="exam 2 has a WFDB record"):
        loader.scan()


@pytest.mark.integration
def test_limit_exams_truncates_annotations(code100_root) -> None:
    loader = Code100Loader(root_dir=code100_root, sampling_rate=300, limit_exams=1)
    assert len(loader) == 1
    assert [s.exam_id for s in loader] == ["1"]


@pytest.mark.integration
def test_accepts_heterogeneous_boolean_integer_annotation_columns(code100_root) -> None:
    header = "id_exam,id_patient," + ",".join(CODE_6CLASS_LABEL_NAMES)
    (code100_root / "annotations.csv").write_text(f"{header}\n1,1001,True,0,1,False,0,1\n")

    sample = next(iter(Code100Loader(root_dir=code100_root, sampling_rate=300)))

    np.testing.assert_array_equal(sample.labels, np.array([1, 0, 1, 0, 0, 1], dtype=np.uint8))


@pytest.mark.integration
@pytest.mark.parametrize("invalid_value", [0.5])
def test_rejects_non_binary_annotation_before_reading_records(
    code100_root,
    monkeypatch,
    invalid_value: float,
) -> None:
    import pandas as pd

    annotations_path = code100_root / "annotations.csv"
    annotations = pd.read_csv(annotations_path)
    label = CODE_6CLASS_LABEL_NAMES[0]
    annotations[label] = annotations[label].astype(float)
    annotations.loc[0, label] = invalid_value
    annotations.to_csv(annotations_path, index=False)
    monkeypatch.setattr(wfdb, "rdrecord", lambda _path: pytest.fail("record was read"))

    loader = Code100Loader(root_dir=code100_root, sampling_rate=300)
    with pytest.raises(LabelContractError, match=r"CODE-100 annotations.*binary"):
        next(iter(loader))


@pytest.mark.unit
@pytest.mark.parametrize("fmt", ["16", "32"])
def test_wfdb_reader_is_bitwise_wfdb_rdrecord(tmp_path, fmt):
    rng = np.random.default_rng(int(fmt))
    for i in range(20):
        n = int(rng.integers(50, 4000))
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
