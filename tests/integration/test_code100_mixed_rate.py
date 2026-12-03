"""CODE-100 mixed-rate build: native 500/600 Hz records resampled to 300 Hz.

The canonical CODE-100 configs read every ``_N1`` record at its own header rate
and resample it to 300 Hz. These tests pin the two facts a merged or rebuilt
file depends on: a 300 Hz exam gives the same graphs as the 300 Hz-only build,
and each exam records the native rate it came from.
"""

from __future__ import annotations

from pathlib import Path

import h5py
import neurokit2 as nk
import numpy as np
import pytest

from config.models import DatasetConfig, load_config
from dataset.builder import process_exam
from dataset.hdf5_writer import DatasetWriter
from dataset.loaders import CODE_6CLASS_LABEL_NAMES, ExamSample
from dataset.loaders.code100 import CODE100_LABEL_TAXONOMY
from dataset.records import unpack_graphs
from dataset.schema import require_dataset_contract
from tests.fixtures.synthetic_graph_hdf5 import make_beat_graph, make_exam_metadata

pytestmark = pytest.mark.integration

_REPO = Path(__file__).resolve().parents[2]
_CONFIG = _REPO / "configs/dataset/turning_points/code100_tp_40hz_12lead_mgap80_bp_norm.json"


def _mixed_config() -> DatasetConfig:
    return load_config(_CONFIG)


def _single_rate_config() -> DatasetConfig:
    payload = _mixed_config().model_dump()
    payload.update(source_variant="wfdb_300hz", sampling_rate=300, resample_to_hz=None)
    return DatasetConfig.model_validate(payload)


def _exam(fs: int) -> ExamSample:
    ecg = nk.ecg_simulate(duration=10, sampling_rate=fs, heart_rate=70, random_state=7)
    gains = np.linspace(0.4, 1.6, 12)[:, None]
    return ExamSample(
        exam_id="100",
        patient_id="7",
        strat_fold=-1,
        labels=np.array([0, 1, 0, 0, 0, 0], dtype=np.uint8),
        label_names=CODE_6CLASS_LABEL_NAMES,
        label_taxonomy=CODE100_LABEL_TAXONOMY,
        signal=(gains * ecg[None, :]).astype(np.float32),
        sampling_rate=fs,
    )


def test_300hz_exam_graphs_equal_the_300hz_only_build():
    single = process_exam(_exam(300), _single_rate_config())
    mixed = process_exam(_exam(300), _mixed_config())
    assert single.success and mixed.success
    assert single.packed is not None and mixed.packed is not None
    assert single.metadata is not None and mixed.metadata is not None
    assert mixed.metadata.source_sampling_rate == single.metadata.source_sampling_rate == 300

    for a, b in zip(
        unpack_graphs(single.packed, exam_id="100"),
        unpack_graphs(mixed.packed, exam_id="100"),
        strict=True,
    ):
        for field in ("lead", "beat_index", "start_sample", "end_sample", "r_peak_sample"):
            assert getattr(a, field) == getattr(b, field)
        for field in ("node_x", "node_t", "node_original_sample", "edge_index"):
            left, right = getattr(a, field), getattr(b, field)
            assert left.dtype == right.dtype
            assert left.tobytes() == right.tobytes()


@pytest.mark.parametrize("fs", [500, 600])
def test_off_rate_exam_graphs_live_at_300hz(fs):
    res = process_exam(_exam(fs), _mixed_config())
    assert res.success and res.packed is not None and res.metadata is not None
    assert res.metadata.source_sampling_rate == fs

    graphs = unpack_graphs(res.packed, exam_id="100")
    assert max(g.end_sample for g in graphs) == 10 * 300 - 1
    for g in graphs:
        expected_t = (g.node_original_sample - g.start_sample) / 300.0
        np.testing.assert_allclose(g.node_t, expected_t, rtol=0, atol=1e-6)


def test_mixed_rate_source_requires_resample_to_hz():
    payload = _mixed_config().model_dump()
    payload["resample_to_hz"] = None
    with pytest.raises(ValueError, match="mixed-rate"):
        DatasetConfig.model_validate(payload)


def _write(path: Path, config: DatasetConfig, source_rates: list[int]) -> Path:
    with DatasetWriter(
        path,
        config=config,
        label_taxonomy=CODE100_LABEL_TAXONOMY,
        label_names=CODE_6CLASS_LABEL_NAMES,
        created_by_version="test",
    ) as writer:
        for i, rate in enumerate(source_rates):
            exam_id = str(i + 1)
            writer.add_exam(
                make_exam_metadata(
                    exam_id,
                    i % 6,
                    -1,
                    label_names=CODE_6CLASS_LABEL_NAMES,
                    label_taxonomy=CODE100_LABEL_TAXONOMY,
                    source_sampling_rate=rate,
                ),
                [make_beat_graph(exam_id=exam_id, lead=0, beat_index=0, sampling_rate=300.0)],
            )
    return path


def test_mixed_rate_file_stores_per_exam_source_rate(tmp_path):
    path = _write(tmp_path / "mixed.h5", _mixed_config(), [300, 600, 500])
    with h5py.File(path, "r") as h5:
        require_dataset_contract(h5, path)
        assert h5["exam_source_sampling_rate"][:].tolist() == [300, 600, 500]
        assert int(h5.attrs["sampling_rate"]) == 300
        assert "source_sampling_rate" not in h5.attrs


def test_mixed_rate_file_without_per_exam_rate_is_rejected(tmp_path):
    path = _write(tmp_path / "mixed.h5", _mixed_config(), [300, 600])
    with h5py.File(path, "a") as h5:
        del h5["exam_source_sampling_rate"]
    with h5py.File(path, "r") as h5, pytest.raises(ValueError, match="requires"):
        require_dataset_contract(h5, path)


def test_single_rate_file_with_off_rate_exam_is_rejected(tmp_path):
    path = _write(tmp_path / "single.h5", _single_rate_config(), [300, 600])
    with h5py.File(path, "r") as h5, pytest.raises(ValueError, match="one source rate"):
        require_dataset_contract(h5, path)
