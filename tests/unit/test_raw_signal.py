from __future__ import annotations

import h5py
import numpy as np
import pytest

from lynx_ecg.config.dataset import DatasetConfig
from lynx_ecg.data.normalization import p95_lead_median_scale
from lynx_ecg.data.raw_signal import _load_raw_twelve_lead, _ptbxl_metadata, load_exam_signal
from lynx_ecg.data.resampling import resample_signal

pytestmark = pytest.mark.unit


def test_raw_signal_lookup_and_rate_checks(tmp_path, monkeypatch):
    raw_path = tmp_path / "code15.hdf5"
    with h5py.File(raw_path, "w") as f:
        f.create_dataset("exam_id", data=np.array([1005, 7, 30021, 42], np.int64))
        vals = np.arange(4, dtype=np.float32)[:, None, None] * np.ones((1, 8, 12), np.float32)
        f.create_dataset("tracings", data=vals)
    monkeypatch.setattr("lynx_ecg.data.raw_signal.resolve_source_path", lambda *a, **k: raw_path)
    got = _load_raw_twelve_lead("code15", "filtered_400hz", "30021", 400)
    np.testing.assert_array_equal(got, np.full((12, 8), 2.0, np.float32))
    with pytest.raises(ValueError, match="not found"):
        _load_raw_twelve_lead("code15", "filtered_400hz", "999", 400)

    _ptbxl_metadata.cache_clear()
    rel = tmp_path / "ptbxl"
    rel.mkdir()
    csv = "ecg_id,filename_lr,filename_hr\n10,records100/00010_lr,records500/00010_hr\n"
    (rel / "ptbxl_database.csv").write_text(csv)
    monkeypatch.setattr(
        "lynx_ecg.data.raw_signal.resolve_source_path", lambda *a, **k: rel / "records100"
    )
    rec = type("R", (), {"fs": 100.0, "p_signal": np.zeros((8, 12), np.float32)})()
    monkeypatch.setattr("wfdb.rdrecord", lambda _p: rec)
    assert _load_raw_twelve_lead("ptbxl", "100hz", "10", 100).shape == (12, 8)
    with pytest.raises(KeyError):
        _load_raw_twelve_lead("ptbxl", "100hz", "999", 100)
    with pytest.raises(ValueError, match="wrong record"):
        _load_raw_twelve_lead("ptbxl", "500hz", "10", 500)


def test_load_exam_signal_scale_identity_and_mismatch(tmp_path, monkeypatch):
    t = np.arange(400) / 400.0
    rows = [(1.0 + 0.1 * k) * np.sin(2 * np.pi * 2.0 * t + k) for k in range(12)]
    base = np.stack(rows, axis=1).astype(np.float32)
    tracings = np.stack([base * (k + 1) for k in range(3)])
    raw_ids, graph_ids = [5, 77, 3], ["77", "3"]
    raw_path, graph_path = tmp_path / "raw.hdf5", tmp_path / "graph.hdf5"
    with h5py.File(raw_path, "w") as f:
        f.create_dataset("exam_id", data=np.array(raw_ids, np.int64))
        f.create_dataset("tracings", data=tracings)
    cfg = DatasetConfig.model_validate(
        {
            "dataset_source": "code15",
            "source_variant": "filtered_400hz",
            "sampling_rate": 400,
            "graph_leads": [0, 1],
            "resample_to_hz": 100,
            "amplitude_normalization": {"method": "p95_lead_median"},
        }
    )
    rs = [resample_signal(tracings[raw_ids.index(int(g))].T, 400, 100) for g in graph_ids]
    scales = [p95_lead_median_scale(x, [0, 1]) for x in rs]
    with h5py.File(graph_path, "w") as f:
        f.attrs["config_json"], f.attrs["sampling_rate"] = cfg.model_dump_json(), 100
        f.create_dataset("exam_id", data=np.array(graph_ids, object))
        f.create_dataset("exam_scale", data=np.array(scales, np.float32))
    monkeypatch.setattr("lynx_ecg.data.raw_signal.resolve_source_path", lambda *a, **k: raw_path)

    with h5py.File(graph_path, "r") as g:
        ex, stored_scale = load_exam_signal(g, 0), float(g["exam_scale"][0])
    assert ex.exam_id == "77" and ex.sampling_rate == 100 and ex.signal.shape == (12, 100)
    assert p95_lead_median_scale(ex.signal, [0, 1]) == pytest.approx(1.0, rel=1e-5)
    np.testing.assert_allclose(ex.signal * stored_scale, rs[0], rtol=1e-4, atol=1e-5)

    with h5py.File(graph_path, "r+") as g:
        g["exam_scale"][1] = 123.0
    with h5py.File(graph_path, "r") as g:
        with pytest.raises(ValueError, match="raw record does not match"):
            load_exam_signal(g, 1)
        with pytest.raises(IndexError):
            load_exam_signal(g, 2)
    with h5py.File(graph_path, "a") as g:
        g.attrs["sampling_rate"] = 400
        del g["exam_scale"]
    with h5py.File(graph_path, "r") as g, pytest.raises(ValueError, match="sampling_rate attr"):
        load_exam_signal(g, 1)
