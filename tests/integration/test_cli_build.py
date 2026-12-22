from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np
import pytest

import lynx_ecg.data.pipeline as build_pipeline
from lynx_ecg.cli.build import main as build_main
from lynx_ecg.cli.qa import main as qa_main
from lynx_ecg.data.records import ExamMetadata, ExamResult
from lynx_ecg.data.sources import CODE_6CLASS_LABEL_NAMES, ExamSample
from tests.fixtures.synthetic_ecg import synthetic_ecg
from tests.fixtures.synthetic_graph_hdf5 import make_compact_exam

pytestmark = pytest.mark.integration
_CODE_LABELS = ["1dAVb", "RBBB", "LBBB", "SB", "ST", "AF"]


def _make_code15(path: Path, n_exams: int = 5, *, flat: bool = False) -> None:
    sigs = np.zeros((n_exams, 4000, 12), dtype=np.float32)
    if not flat:
        for k in range(n_exams):
            ecg = synthetic_ecg(fs=400, hr_bpm=60 + 5 * k, seed=k)
            di, dii = ecg[0], ecg[1]
            ecg[2:6] = np.stack([dii - di, -(di + dii) / 2, di - dii / 2, dii - di / 2])
            sigs[k] = ecg.T
    path.parent.mkdir(parents=True, exist_ok=True)
    labels = np.zeros((n_exams, 6), dtype=np.uint8)
    labels[:, 0] = 1
    with h5py.File(path, "w") as f:
        f.create_dataset("tracings", data=sigs)
        f.create_dataset("exam_id", data=np.arange(n_exams, dtype=np.int64))
        f.create_dataset("patient_id", data=np.arange(n_exams, dtype=np.int64) + 100)
        f.create_dataset("labels", data=labels)
        f.attrs["label_names"] = np.array(_CODE_LABELS, dtype=object)


def _run_build(repo: Path, *extra: str, **cfg_over) -> int:
    p = repo / "configs/dataset/smoke.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    base = {"dataset_source": "code15", "source_variant": "filtered_400hz", "sampling_rate": 400}
    p.write_text(json.dumps({**base, "graph_leads": [0, 1, 11], **cfg_over}))
    return build_main(["--config", str(p), "--repo-root", str(repo), *extra])


def _datasets(path: Path) -> dict[str, tuple]:
    with h5py.File(path, "r") as h5:
        return {k: (str(v.dtype), v.shape, v[()].tolist()) for k, v in h5.items()}


def test_cli_build_limit_overwrite_rollback_and_parallel(tmp_path: Path, monkeypatch) -> None:
    root = tmp_path / "ecg_datasets"
    src = root / "code15/code15_filtered.hdf5"
    monkeypatch.setenv("ECG_DATASETS_ROOT", str(root))
    _make_code15(src, n_exams=5)

    r1 = tmp_path / "r1"
    assert _run_build(r1, "--jobs", "1", "--limit-exams", "3", resample_to_hz=300) == 0
    with h5py.File(next((r1 / "graph_datasets/code15").glob("*.h5")), "r") as f:
        assert int(f.attrs["sampling_rate"]) == 300 and f["exam_id"].shape == (3,)

    r2 = tmp_path / "r2"
    assert _run_build(r2, "--jobs", "1") == 0 and _run_build(r2, "--jobs", "1") == 2
    out_h5 = next((r2 / "graph_datasets/code15").glob("*.h5"))
    assert qa_main(["--h5", str(out_h5), "--workers", "1"]) == 0
    rep = json.loads(next((r2 / "reports").glob("*/report.json")).read_text())
    assert rep["counts"]["n_exams_kept"] == 5 and rep["counts"]["n_graphs_written"] > 0
    orig = _datasets(out_h5)

    _make_code15(src, n_exams=3, flat=True)
    assert _run_build(r2, "--jobs", "1", "--overwrite") == 1 and _datasets(out_h5) == orig

    _make_code15(src, n_exams=4)
    with monkeypatch.context() as mp:
        mp.setattr(
            build_pipeline,
            "validate_dataset",
            lambda *_a, **_k: (_ for _ in ()).throw(ValueError("bad qa")),
        )
        assert _run_build(r2, "--jobs", "1", "--overwrite") == 1 and _datasets(out_h5) == orig

    outs = {}
    for jobs in ("1", "2"):
        rj = tmp_path / f"rj_{jobs}"
        assert _run_build(rj, "--jobs", jobs) == 0
        outs[jobs] = next((rj / "graph_datasets/code15").glob("*.h5"))
    assert _datasets(outs["1"]) == _datasets(outs["2"])
    assert sorted(["1", "10", "100", "2"], key=build_pipeline._exam_sort_key) == [
        "1",
        "2",
        "10",
        "100",
    ]


def test_cli_build_rejects_bad_source_labels_and_contract_drift(
    tmp_path: Path, monkeypatch
) -> None:
    root = tmp_path / "ecg_datasets"
    src = root / "code15/code15_filtered.hdf5"
    monkeypatch.setenv("ECG_DATASETS_ROOT", str(root))
    _make_code15(src, n_exams=3)
    with h5py.File(src, "r+") as f:
        f["labels"][0, 0] = 2
    r1 = tmp_path / "r1"
    assert _run_build(r1, "--jobs", "1") == 2 and not list(
        (r1 / "graph_datasets/code15").glob("*.h5")
    )

    z, lbl = np.zeros((12, 16), np.float32), np.zeros(6, np.uint8)
    s1 = ExamSample("1", "p1", -1, lbl, CODE_6CLASS_LABEL_NAMES, "code15_6class", z, 400)
    s2 = ExamSample("2", "p2", -1, lbl, CODE_6CLASS_LABEL_NAMES, "other_tax", z, 400)
    monkeypatch.setattr(build_pipeline, "get_loader", lambda *_a, **_k: [s1, s2])

    def _fake_exam(s: ExamSample, _c) -> ExamResult:
        m = ExamMetadata(
            s.exam_id, s.patient_id, -1, s.labels, s.label_names, s.label_taxonomy, 400
        )
        return ExamResult(
            s.exam_id,
            True,
            m,
            make_compact_exam(exam_id=s.exam_id, n_leads=3, n_beats=1),
            [],
            1,
            1,
            1,
        )

    monkeypatch.setattr(build_pipeline, "process_exam", _fake_exam)
    r2 = tmp_path / "r2"
    assert _run_build(r2, build={"jobs": 1, "chunk_size": 1}) == 2
    assert not list((r2 / "graph_datasets/code15").glob("*.h5"))
