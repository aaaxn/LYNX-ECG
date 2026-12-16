from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest
import wfdb

from config.models import SignalFilterConfig
from dataset.filtering import apply_bandpass, build_bandpass_sos
from dataset.labels import LabelContractError
from dataset.loaders import ExamSample, prepare_exam_sample
from dataset.loaders.code15 import Code15Loader
from dataset.loaders.ptbxl import PTBXLLoader
from dataset.resampling import resample_signal

pytestmark = pytest.mark.integration

_CANONICAL_LABELS = ["1dAVb", "RBBB", "LBBB", "SB", "AF", "ST"]


def _exam_sample(signal: np.ndarray, sampling_rate: int) -> ExamSample:
    return ExamSample(
        exam_id="1",
        patient_id="p1",
        strat_fold=-1,
        labels=np.zeros(6, dtype=np.uint8),
        label_names=tuple(_CANONICAL_LABELS),
        label_taxonomy="codetest_6class",
        signal=signal.astype(np.float32),
        sampling_rate=sampling_rate,
    )


def _write_code15_h5(
    path: Path,
    *,
    n: int = 2,
    t: int = 5,
    leads: int = 12,
    labels: np.ndarray | None = None,
    label_names: list[str] | None = _CANONICAL_LABELS,
    signals: np.ndarray | None = None,
) -> Path:
    with h5py.File(path, "w") as f:
        data = signals if signals is not None else np.zeros((n, t, leads), dtype=np.float32)
        f.create_dataset("tracings", data=data)
        f.create_dataset("exam_id", data=np.arange(n, dtype=np.int64))
        if labels is not None:
            f.create_dataset("labels", data=labels)
        if label_names is not None:
            f.attrs["label_names"] = np.array(label_names, dtype=object)
    return path


def test_prepare_exam_sample_filters_at_native_rate_and_resamples() -> None:
    rng = np.random.default_rng(1)
    sig = rng.normal(size=(2, 1600)).astype(np.float32)
    sample = _exam_sample(sig, 400)
    np.testing.assert_array_equal(prepare_exam_sample(sample).signal, sig)
    np.testing.assert_array_equal(prepare_exam_sample(sample, resample_to_hz=400).signal, sig)

    sf = SignalFilterConfig(highpass_hz=0.5, lowpass_hz=40.0, order=4)
    out = prepare_exam_sample(sample, signal_filter=sf, resample_to_hz=300)
    sos = build_bandpass_sos(sampling_rate=400, highpass_hz=0.5, lowpass_hz=40.0, order=4)
    np.testing.assert_array_equal(
        out.signal, resample_signal(apply_bandpass(sig, sos=sos), 400, 300)
    )
    assert out.sampling_rate == 300

    sine = np.sin(2.0 * np.pi * 5.0 * (np.arange(800) / 400.0)).astype(np.float32)[None, :]
    res = resample_signal(sine, 400, 300)
    freqs = np.fft.rfftfreq(res.shape[1], d=1.0 / 300)
    assert (
        abs(res.shape[1] - 600) <= 1
        and abs(freqs[int(np.argmax(np.abs(np.fft.rfft(res[0]))))] - 5.0) < 1.0
    )


def test_code15_remaps_labels_transposes_and_iter_batches_matches_iter(tmp_path: Path) -> None:
    physical = ["1dAVb", "RBBB", "LBBB", "SB", "ST", "AF"]
    labels = np.zeros((3, 6), dtype=np.uint8)
    labels[0, physical.index("AF")] = 1
    labels[1, physical.index("ST")] = 1
    p1 = _write_code15_h5(tmp_path / "remap.h5", n=3, labels=labels, label_names=physical)
    samples = list(Code15Loader(p1, dataset_source="codetest", sampling_rate=400))
    assert list(samples[0].label_names) == _CANONICAL_LABELS
    assert samples[0].labels[4] == 1 and samples[0].labels[5] == 0
    assert samples[1].labels[5] == 1 and samples[1].labels[4] == 0

    sigs = np.arange(5 * 16 * 3, dtype=np.float32).reshape(5, 16, 3)
    p2 = _write_code15_h5(
        tmp_path / "batch.h5",
        n=5,
        t=16,
        leads=3,
        labels=np.eye(6, dtype=np.uint8)[:5],
        signals=sigs,
    )
    loader = Code15Loader(p2, dataset_source="code15", sampling_rate=400)
    batches = list(loader.iter_batches(batch_size=2))
    assert [len(b) for b in batches] == [2, 2, 1]
    batched = [s for b in batches for s in b]
    itered = list(Code15Loader(p2, dataset_source="code15", sampling_rate=400))
    assert batched[0].signal.shape == (3, 16)
    np.testing.assert_array_equal(batched[0].signal, sigs[0].T)
    for a, b in zip(batched, itered, strict=True):
        np.testing.assert_array_equal(a.signal, b.signal)
        np.testing.assert_array_equal(a.labels, b.labels)


@pytest.mark.parametrize(
    ("kwargs", "exc", "match"),
    [
        ({"n": 1, "labels": None}, ValueError, "labels"),
        ({"n": 2, "labels": np.zeros((2, 4), np.uint8)}, ValueError, "labels"),
        ({"n": 3, "labels": np.zeros((2, 6), np.uint8)}, ValueError, "labels"),
        ({"n": 2, "labels": np.zeros((3, 6), np.uint8)}, ValueError, "shape"),
        (
            {"n": 1, "labels": np.zeros((1, 6), np.uint8), "label_names": None},
            ValueError,
            "label_names",
        ),
        (
            {"n": 1, "labels": np.full((1, 6), 0.5), "label_names": _CANONICAL_LABELS},
            LabelContractError,
            "binary",
        ),
        (
            {
                "n": 1,
                "labels": np.zeros((1, 7), np.uint8),
                "label_names": [*_CANONICAL_LABELS, "EXTRA"],
            },
            LabelContractError,
            "EXTRA",
        ),
    ],
)
def test_code15_rejects_malformed_contracts(tmp_path: Path, kwargs, exc, match: str) -> None:
    p = _write_code15_h5(tmp_path / "bad.h5", **kwargs)
    with pytest.raises(exc, match=match):
        list(Code15Loader(p, dataset_source="code15", sampling_rate=400))


def _write_ptbxl_release(release: Path, *, rows: int) -> None:
    release.mkdir(parents=True, exist_ok=True)
    header = "ecg_id,patient_id,strat_fold,scp_codes,filename_lr,filename_hr\n"
    body = "".join(
        f"{i},{100 + i},1,\"{{'NORM': 100.0}}\",records100/{i:05d}_lr,records500/{i:05d}_hr\n"
        for i in range(1, rows + 1)
    )
    (release / "ptbxl_database.csv").write_text(header + body)
    (release / "scp_statements.csv").write_text(",diagnostic,diagnostic_class\nNORM,1,NORM\n")


class _StubRecord:
    p_signal = np.zeros((10, 12), dtype=np.float32)


def test_ptbxl_loader_paths_limits_mappings_and_copy_isolation(tmp_path: Path, monkeypatch) -> None:
    release = tmp_path / "release"
    _write_ptbxl_release(release, rows=3)
    monkeypatch.setenv("ECG_DATASETS_ROOT", str(tmp_path / "BOGUS"))
    seen: list[str] = []
    monkeypatch.setattr(wfdb, "rdrecord", lambda p: (seen.append(str(p)), _StubRecord())[1])

    a = PTBXLLoader(
        release_dir=release, sampling_rate=500, limit_exams=1, label_mapping="superclass5"
    )
    b = PTBXLLoader(
        release_dir=release, sampling_rate=500, limit_exams=2, label_mapping="code6_strict"
    )
    assert (len(a), len(b)) == (1, 2)
    (sa,) = list(a)
    sb = list(b)
    assert seen[0].startswith(str(release)) and "BOGUS" not in seen[0]
    assert (
        sa.labels.shape == (5,)
        and sb[0].labels.shape == (6,)
        and sa.label_taxonomy != sb[0].label_taxonomy
    )

    orig = [s.labels.copy() for s in sb]
    for s in sb:
        s.labels[:] = 1 - s.labels
    for s, exp in zip(list(b), orig, strict=True):
        np.testing.assert_array_equal(s.labels, exp)


@pytest.mark.parametrize(
    ("column", "mode", "value"),
    [
        ("patient_id", "drop", None),
        ("patient_id", "set", np.nan),
        ("patient_id", "set", 0),
        ("patient_id", "bool_col", True),
        ("patient_id", "mixed_bool", True),
        ("strat_fold", "set", 11),
    ],
)
def test_ptbxl_rejects_invalid_identity_or_split_metadata(
    tmp_path: Path, column: str, mode: str, value
) -> None:
    release = tmp_path / "release"
    _write_ptbxl_release(release, rows=2)
    csv_path = release / "ptbxl_database.csv"
    df = pd.read_csv(csv_path)
    if mode == "drop":
        df = df.drop(columns=[column])
    elif mode == "bool_col":
        df[column] = value
    elif mode == "mixed_bool":
        df[column] = df[column].astype(object)
        df.loc[1, column] = value
    else:
        df.loc[0, column] = value
    df.to_csv(csv_path, index=False)
    with pytest.raises(ValueError, match=column):
        len(PTBXLLoader(release_dir=release, sampling_rate=500))
