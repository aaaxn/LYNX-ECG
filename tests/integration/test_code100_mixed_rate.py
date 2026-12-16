from __future__ import annotations

from pathlib import Path

import h5py
import neurokit2 as nk
import numpy as np
import pytest

from config.models import DatasetConfig, load_config
from dataset.builder import process_exam
from dataset.loaders import CODE_6CLASS_LABEL_NAMES, ExamSample
from dataset.loaders.code100 import CODE100_LABEL_TAXONOMY
from dataset.schema import require_dataset_contract
from tests.fixtures.synthetic_graph_hdf5 import make_compact_exam, make_exam_metadata, write_exams

pytestmark = pytest.mark.integration

_REPO = Path(__file__).resolve().parents[2]
_CONFIG = _REPO / "configs/dataset/vw_pip/code100_vw_pip_k20_p3_l2_compact_v2_bp05_40_norm.json"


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


def test_300hz_exam_equals_single_rate_build():
    single = process_exam(_exam(300), _single_rate_config())
    mixed = process_exam(_exam(300), _mixed_config())
    assert single.success and mixed.success and single.compact and mixed.compact
    assert single.metadata and mixed.metadata
    assert mixed.metadata.source_sampling_rate == single.metadata.source_sampling_rate == 300
    np.testing.assert_array_equal(single.compact.node_t_sample, mixed.compact.node_t_sample)
    np.testing.assert_array_equal(single.compact.node_y_q, mixed.compact.node_y_q)
    np.testing.assert_array_equal(single.compact.beat_rpeak, mixed.compact.beat_rpeak)


@pytest.mark.parametrize("fs", [500, 600])
def test_off_rate_exam_lives_at_300hz(fs):
    res = process_exam(_exam(fs), _mixed_config())
    assert res.success and res.compact is not None and res.metadata is not None
    assert res.metadata.source_sampling_rate == fs
    assert int(res.compact.beat_end.max()) <= 10 * 300 - 1


def test_mixed_rate_source_requires_resample_to_hz():
    payload = _mixed_config().model_dump()
    payload["resample_to_hz"] = None
    with pytest.raises(ValueError, match="mixed-rate"):
        DatasetConfig.model_validate(payload)


def _write(path: Path, config: DatasetConfig, source_rates: list[int]) -> Path:
    exams = [
        (
            make_exam_metadata(
                str(i + 1),
                i % 6,
                -1,
                label_names=CODE_6CLASS_LABEL_NAMES,
                label_taxonomy=CODE100_LABEL_TAXONOMY,
                source_sampling_rate=rate,
            ),
            make_compact_exam(exam_id=str(i + 1), n_leads=len(config.graph_leads), n_beats=2),
        )
        for i, rate in enumerate(source_rates)
    ]
    return write_exams(path, config, exams)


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
    with h5py.File(path, "r") as h5, pytest.raises(ValueError, match="expected 300 Hz"):
        require_dataset_contract(h5, path)
