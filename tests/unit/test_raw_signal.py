from __future__ import annotations

import h5py
import numpy as np
import pytest

from config.models import DatasetConfig, canonical_config_json
from dataset.normalization import p95_lead_median_scale
from dataset.raw_signal import (
    _check_native_rate,
    _load_raw_twelve_lead,
    _ptbxl_metadata,
    load_preprocessed_exam_signal,
)
from dataset.resampling import resample_signal

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def _clear_ptbxl_metadata_cache():
    _ptbxl_metadata.cache_clear()
    yield
    _ptbxl_metadata.cache_clear()


def _write_raw_h5(path, exam_ids: list[int], n_samples: int = 8, n_leads: int = 12) -> None:
    with h5py.File(path, "w") as f:
        f.create_dataset("exam_id", data=np.asarray(exam_ids, dtype=np.int64))
        tracings = np.zeros((len(exam_ids), n_samples, n_leads), dtype=np.float32)
        for row in range(len(exam_ids)):
            tracings[row, :, :] = float(row)
        f.create_dataset("tracings", data=tracings)


def test_code15_exam_id_lookup_is_not_positional(tmp_path, monkeypatch):
    raw_path = tmp_path / "code15_filtered.hdf5"
    _write_raw_h5(raw_path, [1005, 7, 30021, 42])
    monkeypatch.setattr("dataset.raw_signal.resolve_source_path", lambda *a, **k: raw_path)

    signal = _load_raw_twelve_lead("code15", "filtered_400hz", "30021", 400)

    assert signal.shape == (12, 8)
    np.testing.assert_array_equal(signal, np.full((12, 8), 2.0, dtype=np.float32))
    with pytest.raises(ValueError, match="not found"):
        _load_raw_twelve_lead("code15", "filtered_400hz", "999", 400)


def test_check_native_rate_mismatch_raises():
    with pytest.raises(ValueError, match="wrong record for this exam_id"):
        _check_native_rate(500, 400, "42")
    _check_native_rate(400, 400, "42")


def _write_ptbxl_csv(path, rows: list[tuple[int, str, str]]) -> None:
    with open(path / "ptbxl_database.csv", "w") as f:
        f.write("ecg_id,filename_lr,filename_hr\n")
        for ecg_id, filename_lr, filename_hr in rows:
            f.write(f"{ecg_id},{filename_lr},{filename_hr}\n")


def test_ptbxl_reads_release_metadata_next_to_the_records_dir(tmp_path, monkeypatch):
    release_dir = tmp_path / "ptbxl_release"
    release_dir.mkdir()
    _write_ptbxl_csv(
        release_dir,
        [(10, "records100/00000/00010_lr", "records500/00000/00010_hr")],
    )
    monkeypatch.setattr(
        "dataset.raw_signal.resolve_source_path", lambda *a, **k: release_dir / "records100"
    )

    captured_paths: list[str] = []

    def fake_rdrecord(path):
        captured_paths.append(path)

        class _Record:
            fs = 100.0
            p_signal = np.zeros((8, 12), dtype=np.float32)

        return _Record()

    monkeypatch.setattr("wfdb.rdrecord", fake_rdrecord)

    signal = _load_raw_twelve_lead("ptbxl", "100hz", "10", 100)

    assert signal.shape == (12, 8)
    assert captured_paths == [str(release_dir / "records100/00000/00010_lr")]
    with pytest.raises(KeyError):
        _load_raw_twelve_lead("ptbxl", "100hz", "999", 100)
    with pytest.raises(ValueError, match="wrong record"):
        _load_raw_twelve_lead("ptbxl", "500hz", "10", 500)


def _graph_config(**overrides) -> DatasetConfig:
    payload = {
        "dataset_source": "code15",
        "source_variant": "filtered_400hz",
        "sampling_rate": 400,
        "graph_leads": [0, 1],
        "resample_to_hz": 100,
        "amplitude_normalization": {"method": "p95_lead_median"},
    }
    payload.update(overrides)
    return DatasetConfig.model_validate(payload)


def _raw_tracing(rng: np.random.Generator, n_samples: int) -> np.ndarray:
    t = np.arange(n_samples) / 400.0
    leads = [
        (1.0 + 0.1 * k) * np.sin(2 * np.pi * 1.2 * t + k) + 0.05 * rng.standard_normal(n_samples)
        for k in range(12)
    ]
    return np.stack(leads, axis=1).astype(np.float32)


def _write_graph_and_raw(tmp_path, config: DatasetConfig, *, scale_override: float | None = None):
    rng = np.random.default_rng(0)
    raw_ids = [5, 77, 3]
    n_samples = 4000
    tracings = np.stack([_raw_tracing(rng, n_samples) * (k + 1) for k in range(3)])
    raw_path = tmp_path / "raw.hdf5"
    with h5py.File(raw_path, "w") as f:
        f.create_dataset("exam_id", data=np.asarray(raw_ids, dtype=np.int64))
        f.create_dataset("tracings", data=tracings)

    graph_path = tmp_path / "graph.hdf5"
    graph_ids = ["77", "3"]
    scales = []
    for gid in graph_ids:
        raw = tracings[raw_ids.index(int(gid))].T
        if config.resample_to_hz is not None:
            raw = resample_signal(raw, 400, int(config.resample_to_hz))
        scale = p95_lead_median_scale(raw, config.graph_leads)
        scales.append(1.0 if config.amplitude_normalization is None or scale is None else scale)
    with h5py.File(graph_path, "w") as f:
        f.attrs["config_json"] = canonical_config_json(config)
        f.attrs["sampling_rate"] = int(config.effective_sampling_rate)
        f.create_dataset("exam_id", data=np.asarray(graph_ids, dtype=object))
        stored = np.asarray(scales, dtype=np.float32)
        if scale_override is not None:
            stored[:] = scale_override
        f.create_dataset("exam_scale", data=stored)
        f.create_dataset("exam_source_sampling_rate", data=np.full(2, 400, dtype=np.int16))
    return raw_path, graph_path, tracings, raw_ids


def test_load_preprocessed_exam_signal_matches_build_scale_and_identity(tmp_path, monkeypatch):
    config = _graph_config()
    raw_path, graph_path, tracings, raw_ids = _write_graph_and_raw(tmp_path, config)
    monkeypatch.setattr("dataset.raw_signal.resolve_source_path", lambda *a, **k: raw_path)

    with h5py.File(graph_path, "r") as graph:
        stored_scale = float(graph["exam_scale"][0])
        exam = load_preprocessed_exam_signal(graph, 0)

    assert exam.exam_id == "77"
    assert exam.sampling_rate == 100
    assert exam.signal.shape == (12, 1000)
    assert exam.signal.dtype == np.float32
    assert (exam.dataset_source, exam.source_variant) == ("code15", "filtered_400hz")
    assert p95_lead_median_scale(exam.signal, config.graph_leads) == pytest.approx(1.0, rel=1e-5)
    raw = tracings[raw_ids.index(77)].T
    assert stored_scale > 1.0
    np.testing.assert_allclose(
        exam.signal * stored_scale, resample_signal(raw, 400, 100), rtol=1e-4, atol=1e-5
    )
    corr = np.corrcoef(exam.signal[0], raw[0, ::4])[0, 1]
    assert corr > 0.99


def test_load_preprocessed_exam_signal_rejects_mismatched_scale_and_rate(tmp_path, monkeypatch):
    config = _graph_config()
    raw_path, graph_path, _, _ = _write_graph_and_raw(tmp_path, config, scale_override=123.0)
    monkeypatch.setattr("dataset.raw_signal.resolve_source_path", lambda *a, **k: raw_path)
    with h5py.File(graph_path, "r") as graph:
        with pytest.raises(ValueError, match="raw record does not match"):
            load_preprocessed_exam_signal(graph, 1)
        with pytest.raises(IndexError):
            load_preprocessed_exam_signal(graph, 2)

    with h5py.File(graph_path, "a") as graph:
        graph.attrs["sampling_rate"] = 400
        del graph["exam_scale"]
    with (
        h5py.File(graph_path, "r") as graph,
        pytest.raises(ValueError, match="sampling_rate attr"),
    ):
        load_preprocessed_exam_signal(graph, 1)


def test_load_without_normalization_keeps_raw_amplitude(tmp_path, monkeypatch):
    config = _graph_config(amplitude_normalization=None, resample_to_hz=None)
    raw_path, graph_path, tracings, raw_ids = _write_graph_and_raw(tmp_path, config)
    monkeypatch.setattr("dataset.raw_signal.resolve_source_path", lambda *a, **k: raw_path)
    with h5py.File(graph_path, "r") as graph:
        exam = load_preprocessed_exam_signal(graph, 1)
    assert exam.exam_id == "3"
    assert exam.sampling_rate == 400
    np.testing.assert_array_equal(exam.signal, tracings[raw_ids.index(3)].T)
