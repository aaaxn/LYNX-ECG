from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pytest

from lynx_ecg.config.dataset import DatasetConfig, load_config
from lynx_ecg.data.exam import process_exam
from lynx_ecg.data.schema import require_dataset_contract
from lynx_ecg.data.sources import CODE_6CLASS_LABEL_NAMES, ExamSample
from lynx_ecg.data.sources.code100 import CODE100_LABEL_TAXONOMY
from tests.fixtures.synthetic_ecg import synthetic_ecg
from tests.fixtures.synthetic_graph_hdf5 import make_compact_exam, make_exam_metadata, write_exams

pytestmark = pytest.mark.integration
_CONFIG = Path(__file__).resolve().parents[2] / "configs/dataset/code100.json"


def _exam(fs: int) -> ExamSample:
    lab = np.array([0, 1, 0, 0, 0, 0], np.uint8)
    sig = synthetic_ecg(fs=fs, hr_bpm=70, seed=7)
    return ExamSample("100", "7", -1, lab, CODE_6CLASS_LABEL_NAMES, CODE100_LABEL_TAXONOMY, sig, fs)


def test_mixed_rate_processing_and_hdf5_contract(tmp_path: Path) -> None:
    mixed_cfg = load_config(_CONFIG)
    d = mixed_cfg.model_dump()
    single_cfg = DatasetConfig.model_validate(
        {**d, "source_variant": "wfdb_300hz", "sampling_rate": 300, "resample_to_hz": None}
    )
    s300, m300 = process_exam(_exam(300), single_cfg), process_exam(_exam(300), mixed_cfg)
    assert s300.success and m300.success and s300.batch and m300.batch
    np.testing.assert_array_equal(s300.batch.node_t_sample, m300.batch.node_t_sample)
    np.testing.assert_array_equal(s300.batch.node_y_q, m300.batch.node_y_q)
    for fs in (500, 600):
        res = process_exam(_exam(fs), mixed_cfg)
        assert res.success and res.metadata and res.batch
        assert res.metadata.source_sampling_rate == fs and int(res.batch.beat_end.max()) < 3000

    with pytest.raises(ValueError, match="mixed-rate"):
        DatasetConfig.model_validate({**d, "resample_to_hz": None})

    kw = {"label_names": CODE_6CLASS_LABEL_NAMES, "label_taxonomy": CODE100_LABEL_TAXONOMY}

    def _write(path: Path, cfg: DatasetConfig, rates: list[int]) -> Path:
        exams = [
            (
                make_exam_metadata(str(i + 1), i % 6, -1, source_sampling_rate=r, **kw),
                make_compact_exam(exam_id=str(i + 1), n_leads=12, n_beats=2),
            )
            for i, r in enumerate(rates)
        ]
        return write_exams(path, cfg, exams)

    mp = _write(tmp_path / "mixed.h5", mixed_cfg, [300, 600, 500])
    with h5py.File(mp, "r") as h5:
        require_dataset_contract(h5, mp)
        assert h5["exam_source_sampling_rate"][:].tolist() == [300, 600, 500]
        assert "source_sampling_rate" not in h5.attrs
    with h5py.File(mp, "a") as h5:
        del h5["exam_source_sampling_rate"]
    with h5py.File(mp, "r") as h5, pytest.raises(ValueError, match="requires"):
        require_dataset_contract(h5, mp)
    sp = _write(tmp_path / "single.h5", single_cfg, [300, 600])
    with h5py.File(sp, "r") as h5, pytest.raises(ValueError, match="expected 300 Hz"):
        require_dataset_contract(h5, sp)
