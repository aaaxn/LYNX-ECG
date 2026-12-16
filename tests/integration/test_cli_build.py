from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np
import pytest

import cli.build as build_cli
import dataset.pipeline as build_pipeline
from cli.build import main as build_main
from cli.qa import main as qa_main
from dataset.loaders import ExamSample
from dataset.records import ExamMetadata, ExamResult, LeadSummary
from tests.fixtures.synthetic_graph_hdf5 import make_compact_exam

pytestmark = pytest.mark.integration
_CODE_LABELS = ["1dAVb", "RBBB", "LBBB", "SB", "ST", "AF"]


def _make_code15(path: Path, n_exams: int = 5, *, flat: bool = False) -> None:
    rng, n_samples = np.random.default_rng(42), 4096
    sigs = np.zeros((n_exams, n_samples, 12), dtype=np.float32)
    if not flat:
        for k in range(n_exams):
            period = int(400 * 60 / (60 + (k * 5) % 40))
            sig = 0.05 * np.sin(2 * np.pi * np.arange(n_samples) / 400.0)
            for r in range(period // 2, n_samples, period):
                for d in range(-2, 3):
                    if 0 <= r + d < n_samples:
                        sig[r + d] += 1.0 - abs(d) / 3.0
                for d in range(-3, 4):
                    if 0 <= r + 32 + d < n_samples:
                        sig[r + 32 + d] += 0.15 * (1.0 - abs(d) / 4.0)
            for ld in range(12):
                sigs[k, :, ld] = (
                    sig * (0.7 + 0.05 * ld)
                    + rng.standard_normal(n_samples).astype(np.float32) * 0.001
                )
            di, dii = sigs[k, :, 0], sigs[k, :, 1]
            sigs[k, :, 2:6] = np.stack(
                [dii - di, -(di + dii) / 2, di - dii / 2, dii - di / 2], axis=1
            )
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        f.create_dataset("tracings", data=sigs)
        f.create_dataset("exam_id", data=np.arange(n_exams, dtype=np.int64))
        f.create_dataset("patient_id", data=np.arange(n_exams, dtype=np.int64) + 100)
        labels = np.zeros((n_exams, 6), dtype=np.uint8)
        labels[:, 0] = 1
        f.create_dataset("labels", data=labels)
        f.attrs["label_names"] = np.array(_CODE_LABELS, dtype=object)


def _cfg(repo: Path, **overrides) -> Path:
    p = repo / "configs" / "dataset" / "smoke_test.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "dataset_source": "code15",
        "source_variant": "filtered_400hz",
        "sampling_rate": 400,
        "graph_leads": [0, 1, 11],
        "rpeak_detection": {"method": "global_vcg", "post_r_fraction": 0.5},
        **overrides,
    }
    p.write_text(json.dumps(payload))
    return p


def _obs(path: Path) -> tuple[dict, dict]:
    fmt = lambda v: (str(np.asarray(v).dtype), np.asarray(v).shape, repr(np.asarray(v).tolist()))  # noqa: E731
    with h5py.File(path, "r") as h5:
        return (
            {k: fmt(v) for k, v in h5.attrs.items()},
            {k: fmt(v[()]) for k, v in h5.items() if isinstance(v, h5py.Dataset)},
        )


def test_cli_build_limit_overwrite_rollback_and_parallel_parity(
    tmp_path: Path, monkeypatch
) -> None:
    root = tmp_path / "ecg_datasets"
    src = root / "code15" / "code15_filtered.hdf5"
    monkeypatch.setenv("ECG_DATASETS_ROOT", str(root))
    _make_code15(src, n_exams=5)

    r1 = tmp_path / "r1"
    cfg_rs = _cfg(r1, resample_to_hz=300)
    assert (
        build_main(
            ["--config", str(cfg_rs), "--repo-root", str(r1), "--jobs", "1", "--limit-exams", "3"]
        )
        == 0
    )
    h5_rs = next((r1 / "graph_datasets" / "code15").glob("*.h5"))
    assert "resample-300hz" in h5_rs.name and h5_rs.name.endswith("__limit-3.h5")
    with h5py.File(h5_rs, "r") as f:
        assert int(f.attrs["sampling_rate"]) == 300 and f["exam_id"].shape == (3,)

    r2 = tmp_path / "r2"
    cfg2 = _cfg(r2)
    args = ["--config", str(cfg2), "--repo-root", str(r2), "--jobs", "1"]
    assert build_main(args) == 0 and build_main(args) == 2
    out_h5 = next((r2 / "graph_datasets" / "code15").glob("*.h5"))
    assert qa_main(["--h5", str(out_h5), "--workers", "1"]) == 0
    orig = _obs(out_h5)

    _make_code15(src, n_exams=3, flat=True)
    assert build_main([*args, "--overwrite"]) == 1 and _obs(out_h5) == orig

    _make_code15(src, n_exams=4)
    with monkeypatch.context() as mp:
        mp.setattr(
            build_cli,
            "validate_dataset",
            lambda *_a, **_k: (_ for _ in ()).throw(ValueError("bad qa")),
        )
        assert build_main([*args, "--overwrite"]) == 1 and _obs(out_h5) == orig
    assert not list(out_h5.parent.glob(f".{out_h5.name}.*.tmp"))

    outs = {}
    for jobs in ("1", "2"):
        rj = tmp_path / f"rj_{jobs}"
        assert build_main(["--config", str(_cfg(rj)), "--repo-root", str(rj), "--jobs", jobs]) == 0
        outs[jobs] = next((rj / "graph_datasets" / "code15").glob("*.h5"))
    assert _obs(outs["1"])[1] == _obs(outs["2"])[1]
    assert sorted(["1", "10", "100", "2", "9999"], key=build_cli._exam_sort_key) == [
        "1",
        "2",
        "10",
        "100",
        "9999",
    ]


def test_cli_build_rejects_bad_source_labels_and_contract_drift(
    tmp_path: Path, monkeypatch
) -> None:
    root = tmp_path / "ecg_datasets"
    src = root / "code15" / "code15_filtered.hdf5"
    monkeypatch.setenv("ECG_DATASETS_ROOT", str(root))
    _make_code15(src, n_exams=3)
    with h5py.File(src, "r+") as f:
        f["labels"][0, 0] = 2
    r1 = tmp_path / "r1"
    assert build_main(["--config", str(_cfg(r1)), "--repo-root", str(r1), "--jobs", "1"]) == 2
    assert not list((r1 / "graph_datasets" / "code15").glob("*.h5"))

    names = ("1dAVb", "RBBB", "LBBB", "SB", "AF", "ST")
    s1 = ExamSample(
        "1",
        "p1",
        -1,
        np.zeros(6, np.uint8),
        names,
        "code15_6class",
        np.zeros((12, 16), np.float32),
        400,
    )
    s2 = ExamSample(
        "2",
        "p2",
        -1,
        np.zeros(6, np.uint8),
        names,
        "other_tax",
        np.zeros((12, 16), np.float32),
        400,
    )

    class DriftLoader:
        def __len__(self):
            return 2

        def __iter__(self):
            return iter((s1, s2))

        def iter_batches(self, batch_size):
            del batch_size
            yield [s1]
            yield [s2]

    def fake_proc(sample, _config):
        meta = ExamMetadata(
            sample.exam_id,
            sample.patient_id,
            -1,
            sample.labels,
            sample.label_names,
            sample.label_taxonomy,
            400,
        )
        return ExamResult(
            sample.exam_id,
            True,
            metadata=meta,
            leads=[LeadSummary(0, True, 1)],
            compact=make_compact_exam(exam_id=sample.exam_id, n_leads=3, n_beats=1),
        )

    r2 = tmp_path / "r2"
    monkeypatch.setattr(build_cli, "get_loader", lambda *_a, **_k: DriftLoader())
    monkeypatch.setattr(build_pipeline, "process_exam", fake_proc)
    assert (
        build_main(
            ["--config", str(_cfg(r2, build={"jobs": 1, "chunk_size": 1})), "--repo-root", str(r2)]
        )
        == 2
    )
    assert not list((r2 / "graph_datasets" / "code15").glob("*.h5"))
