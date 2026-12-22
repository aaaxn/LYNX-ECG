from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest
import wfdb
from pydantic import ValidationError

from lynx_ecg.config.dataset import DatasetConfig
from lynx_ecg.data.resampling import resample_signal
from lynx_ecg.data.sources import CODE_6CLASS_LABEL_NAMES
from lynx_ecg.data.sources.code15 import Code15Loader
from lynx_ecg.data.sources.ptbxl import (
    PTBXL_CODE6_STRICT_TAXONOMY,
    PTBXL_SUPERCLASS_NAMES,
    PTBXL_SUPERCLASS_TAXONOMY,
    PTBXLLoader,
    code6_labels_from_scp,
)
from lynx_ecg.data.variants import get_datasets_root

pytestmark = pytest.mark.integration
_LABELS = list(CODE_6CLASS_LABEL_NAMES)


def _write_h5(path: Path, n=2, t=5, leads=12, labels=None, names=_LABELS, sigs=None) -> Path:
    with h5py.File(path, "w") as f:
        f.create_dataset(
            "tracings", data=np.zeros((n, t, leads), np.float32) if sigs is None else sigs
        )
        f.create_dataset("exam_id", data=np.arange(n, dtype=np.int64))
        if labels is not None:
            f.create_dataset("labels", data=labels)
        if names is not None:
            f.attrs["label_names"] = np.array(names, dtype=object)
    return path


def test_resample_code15_remap_and_unset_datasets_root(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("ECG_DATASETS_ROOT", raising=False)
    with pytest.raises(RuntimeError, match="ECG_DATASETS_ROOT"):
        get_datasets_root()

    sine = np.sin(2.0 * np.pi * 5.0 * (np.arange(800) / 400.0)).astype(np.float32)[None, :]
    res = resample_signal(sine, 400, 300)
    freqs = np.fft.rfftfreq(res.shape[1], d=1.0 / 300)
    peak_hz = freqs[int(np.argmax(np.abs(np.fft.rfft(res[0]))))]
    assert abs(res.shape[1] - 600) <= 1 and abs(peak_hz - 5.0) < 1.0

    phys = ["1dAVb", "RBBB", "LBBB", "SB", "ST", "AF"]
    lbl = np.zeros((3, 6), np.uint8)
    lbl[0, 5] = lbl[1, 4] = 1
    p1 = _write_h5(tmp_path / "r.h5", 3, labels=lbl, names=phys)
    s0, s1, _ = list(Code15Loader(p1, "codetest", 400))
    assert list(s0.label_names) == _LABELS and s0.labels[4] == 1 and s1.labels[5] == 1

    sigs = np.arange(5 * 16 * 3, dtype=np.float32).reshape(5, 16, 3)
    p2 = _write_h5(tmp_path / "b.h5", 5, 16, 3, labels=np.eye(6, dtype=np.uint8)[:5], sigs=sigs)
    loaded = list(Code15Loader(p2, "code15", 400, limit_exams=3))
    assert len(loaded) == 3
    np.testing.assert_array_equal(loaded[0].signal, sigs[0].T)


@pytest.mark.parametrize(
    ("kw", "match"),
    [
        ({"n": 1, "labels": None}, "labels"),
        ({"n": 2, "labels": np.zeros((2, 4), np.uint8)}, "labels"),
        ({"n": 1, "labels": np.zeros((1, 6), np.uint8), "names": None}, "label_names"),
        ({"n": 1, "labels": np.full((1, 6), 0.5)}, "binary"),
        ({"n": 1, "labels": np.zeros((1, 7), np.uint8), "names": [*_LABELS, "EXTRA"]}, "EXTRA"),
    ],
)
def test_code15_rejects_malformed_contracts(tmp_path: Path, kw, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        list(Code15Loader(_write_h5(tmp_path / "bad.h5", **kw), "code15", 400))


def _write_ptbxl(rel: Path, rows: int = 2) -> None:
    rel.mkdir(parents=True, exist_ok=True)
    body = "".join(
        f"{i},{100 + i},1,\"{{'CRBBB': 100.0}}\",records100/{i:05d}_lr,records500/{i:05d}_hr\n"
        for i in range(1, rows + 1)
    )
    (rel / "ptbxl_database.csv").write_text(
        "ecg_id,patient_id,strat_fold,scp_codes,filename_lr,filename_hr\n" + body
    )
    (rel / "scp_statements.csv").write_text(",diagnostic,diagnostic_class\nCRBBB,1,CD\n")


def test_ptbxl_loader_mappings_scp_rules_and_invalid_metadata(tmp_path: Path, monkeypatch) -> None:
    idx = {name: i for i, name in enumerate(CODE_6CLASS_LABEL_NAMES)}
    z = code6_labels_from_scp({"AFIB": 0.0, "SBRAD": 0.0, "STACH": 0.0})
    assert z.dtype == np.uint8 and (z[idx["AF"]], z[idx["SB"]], z[idx["ST"]]) == (1, 1, 1)
    pairs = (
        ({"AFIB": 100.0}, {"AFLT": 100.0}, "AF"),
        ({"1AVB": 0.0}, {"2AVB": 100.0, "3AVB": 100.0}, "1dAVb"),
        ({"CRBBB": 0.0}, {"IRBBB": 0.0}, "RBBB"),
        ({"CLBBB": 0.0}, {"ILBBB": 0.0}, "LBBB"),
    )
    for pos_s, neg_s, cls in pairs:
        assert code6_labels_from_scp(pos_s)[idx[cls]] == 1
        assert code6_labels_from_scp(neg_s)[idx[cls]] == 0
    assert code6_labels_from_scp({"NORM": 100.0, "SR": 0.0}).sum() == 0

    rel = tmp_path / "rel"
    _write_ptbxl(rel, rows=3)
    rec = type("R", (), {"p_signal": np.zeros((10, 12), np.float32)})()
    monkeypatch.setattr(wfdb, "rdrecord", lambda _p: rec)
    a = list(PTBXLLoader(rel, 500, limit_exams=1, label_mapping="superclass5"))
    b = list(PTBXLLoader(rel, 500, limit_exams=2, label_mapping="code6_strict"))
    assert len(a) == 1 and a[0].label_names == PTBXL_SUPERCLASS_NAMES and a[0].labels[3] == 1
    assert a[0].label_taxonomy == PTBXL_SUPERCLASS_TAXONOMY
    assert len(b) == 2 and b[0].label_names == CODE_6CLASS_LABEL_NAMES and b[0].labels[1] == 1
    assert b[0].label_taxonomy == PTBXL_CODE6_STRICT_TAXONOMY
    with pytest.raises(ValueError, match="label_mapping"):
        PTBXLLoader(rel, 500, label_mapping="bad")
    bad_cfg = {"dataset_source": "code15", "source_variant": "filtered_400hz", "sampling_rate": 400}
    with pytest.raises(ValidationError, match="ptbxl_label_mapping"):
        DatasetConfig.model_validate(
            {**bad_cfg, "graph_leads": [0], "ptbxl_label_mapping": "code6_strict"}
        )

    cases = (
        ("patient_id", None),
        ("patient_id", np.nan),
        ("patient_id", 0),
        ("patient_id", True),
        ("strat_fold", 11),
    )
    for col, val in cases:
        bad = tmp_path / f"bad_{col}_{val}"
        _write_ptbxl(bad)
        df = pd.read_csv(bad / "ptbxl_database.csv")
        df = df.drop(columns=[col]) if val is None else df.assign(**{col: val})
        df.to_csv(bad / "ptbxl_database.csv", index=False)
        with pytest.raises(ValueError, match=col):
            list(PTBXLLoader(bad, 500))
