"""``explain_model.py`` end to end on tiny exams: the analyses, leakage refusals and resume."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import explain_model
import h5py
import numpy as np
import pytest

from lynx_ecg.data.raw_signal import ExamSignal
from lynx_ecg.explain import analyses
from lynx_ecg.explain import delineation as prominence
from lynx_ecg.explain.delineation import ExamDelineation
from lynx_ecg.explain.timeline import ExamTimeline
from lynx_ecg.training.graph_file import GraphFile
from tests.fixtures.training import (
    CHAIN,
    CLASS_NAMES,
    DUAL,
    split_of,
    write_checkpoint,
    write_graph_file,
)

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def base(tmp_path_factory: pytest.TempPathFactory) -> GraphFile:
    return write_graph_file(tmp_path_factory.mktemp("explain") / "base.h5", n_exams=4)


def variant(
    base: GraphFile,
    path: Path,
    *,
    ids: list[str] | None = None,
    code100: bool = False,
    classes: tuple[str, ...] | None = None,
) -> GraphFile:
    """A copy of ``base`` under other exam IDs, as a CODE-100% file, or in another class order."""
    shutil.copy(base.path, path)
    with h5py.File(path, "r+") as h5:
        if ids is not None:
            del h5["exam_id"]
            h5.create_dataset("exam_id", data=np.array(ids, dtype="S16"))
        if code100:
            source = {"dataset_source": "code100", "source_variant": "wfdb"}
            config = json.loads(h5.attrs["config_json"]) | source
            config |= {"sampling_rate": None, "resample_to_hz": 500}
            h5.attrs["config_json"] = json.dumps(config)
            h5.attrs.update(source)
            del h5.attrs["source_sampling_rate"]
        if classes is not None:
            h5.attrs["exam_label_names"] = list(classes)
    return GraphFile.read(path)


def run(argv: list[str], out: Path) -> dict:
    assert explain_model.main([*argv, "--device", "cpu", "--output", str(out)]) == 0
    return json.loads(out.read_text())


def arguments(file: GraphFile, *ckpts: Path, **options: Any) -> list[str]:
    argv = ["--dataset", str(file.path), "--ckpt", *map(str, ckpts)]
    for name, value in options.items():
        argv += [f"--{name.replace('_', '-')}", *([] if value is True else [str(value)])]
    return argv


@pytest.fixture
def delineator(monkeypatch: pytest.MonkeyPatch):
    """Landmarks at fixed offsets from each R peak; the third beat has no T wave."""

    def signal(_h5: Any, exam_idx: int) -> ExamSignal:
        leads = np.zeros((12, 3000), dtype=np.float32)
        return ExamSignal(str(exam_idx), leads, 500, "code15", "synthetic")

    def install(no_pr: bool = False) -> None:
        def delineate(_signal: np.ndarray, timeline: ExamTimeline) -> ExamDelineation:
            marks = np.array([b.r_peak for b in timeline.beats])[:, None] + np.array(
                [-80.0, -25, 25, 75, 200]
            )
            if no_pr:
                marks[:, 0] = np.nan
            else:
                marks[[b.index == 2 for b in timeline.beats], 3:] = np.nan
            pairs = ((0, 1), (1, 2), (3, 4))
            found = np.stack([np.isfinite(marks[:, a] + marks[:, b]) for a, b in pairs], axis=1)
            return ExamDelineation(marks, found, np.zeros(len(timeline.beats), dtype=bool))

        monkeypatch.setattr(analyses, "load_exam_signal", signal)
        monkeypatch.setattr(prominence, "delineate_exam", delineate)

    return install


@pytest.mark.parametrize(
    ("options", "representation", "n_pathways"),
    [
        ({}, DUAL, 5),
        ({"rhythm": "learned"}, CHAIN, 4),
        ({"rhythm": "learned", "beat_encoder_type": "pointwise"}, CHAIN, 4),
    ],
    ids=["visibility", "chain", "pointwise"],
)
def test_all_analyses_run_and_agree_with_the_model(
    base, tmp_path: Path, options: dict[str, Any], representation, n_pathways: int
) -> None:
    ckpt = write_checkpoint(tmp_path / "m.pt", base, representation=representation, **options)
    argv = arguments(base, ckpt, limit=1, ig_steps=4, bootstrap_resamples=100)
    report = run(argv, tmp_path / "explain.json")
    assert report["n_exams"] == 1
    assert report["max_timeline_logit_parity"] < 1e-4
    assert report["max_lead_factorization_gap"] < 1e-4
    record = report["exams"][0]
    assert len(analyses.ANALYSES) == 10 and set(analyses.ANALYSES) <= set(record)
    target = record["positive_classes"][0]
    assert {f"uniform_rate_{b}bpm" for b in (40, 50, 60, 80, 100, 120)} <= set(record["rhythm"])
    assert len(record["segment_sweep"]["fixed"]) == 9
    assert len(record["region_shapley"]["fixed"][target]["states"]) == 8
    assert "pairs_logit" in record["lead_interactions"]["canonical"]
    assert "pairs_logit" not in record["lead_interactions"]["rbbb"]
    assert len(record["pathways"]["pathways"]) == n_pathways


def test_seeds_delineation_baseline_jsonl_and_aggregate(base, tmp_path: Path, delineator) -> None:
    delineator()
    train = variant(base, tmp_path / "train.h5", ids=["U0", "U1", "U2", "U3"], code100=True)
    split = split_of(train, [1, 1, 1, 2])
    ckpts = [
        write_checkpoint(tmp_path / f"s{s}.pt", train, seed=s, threshold=0.3, split=split)
        for s in (0, 1)
    ]
    jsonl = tmp_path / "records.jsonl"
    argv = arguments(
        base,
        *ckpts,
        limit=4,
        ig_steps=4,
        threshold_mode="fixed05",
        delineation="both",
        availability="both",
        include_negatives=True,
        ig_baseline_dataset=train.path,
        bootstrap_resamples=100,
        rate_bpms="50,80,120",
        segment_factors="1.25",
        records_jsonl=jsonl,
    )
    report = run(argv, tmp_path / "explain.json")

    header, *records = [json.loads(line) for line in jsonl.read_text().splitlines()]
    assert "_meta" in header
    assert "exams" not in report and report["records_jsonl"] == str(jsonl)
    assert (report["n_seeds"], report["n_exams"], report["n_records"], len(records)) == (2, 4, 8, 8)
    assert all(set(t.values()) == {0.5} for t in report["thresholds"].values())
    assert report["ig_baseline_train_part_only"] is True
    run([*argv, "--resume"], tmp_path / "again.json")
    assert len(jsonl.read_text().splitlines()) == 9

    rules = ("beat_complete", "per_region")
    variants = {"fixed"} | {f"{k}:{r}" for k in ("prominence", "fixed_common") for r in rules}
    for record in records:
        assert set(record["mask_variants"]) == variants
        assert record["delineation"]["complete_fraction"] == pytest.approx(2 / 3)
        assert {"interval_preserving_rate_50bpm", "uniform_rate_120bpm"} <= set(record["rhythm"])
        assert set(record["segment_sweep"]) == {"fixed", "prominence"}
        assert all("feature_median" in entry for entry in record["ig"].values())

    found = report["aggregate"]
    assert variants <= set(found["regional"])
    for per_class in found["regional"].values():
        for roles in per_class.values():
            for role, summary in roles.items():
                assert summary["direction"] == ("rule_out" if role == "negative" else "positive")
                assert summary["n_verdicts"] == 2 * summary["n_exams"]
    sb = found["rhythm"]["rate_crossings"]["SB"]["negative"]["uniform_rate"]
    assert (sb["direction"], sb["bpms"], sb["n_exams"]) == ("falling", [50.0, 80.0, 120.0], 3)
    assert set(found["rhythm"]["sequence_retention"]) == {"1dAVb", "RBBB", "LBBB", "SB"}
    assert set(found["pathways"]) == {"readout_branches", "pathways", "rhythm_swaps"}


@pytest.mark.parametrize(("mode", "threshold"), [("ckpt", 0.3), ("fixed05", 0.5)])
def test_threshold_modes(base, tmp_path: Path, mode: str, threshold: float) -> None:
    ckpt = write_checkpoint(tmp_path / "m.pt", base, threshold=0.3)
    argv = arguments(base, ckpt, limit=1, analyses="attention", threshold_mode=mode)
    report = run(argv, tmp_path / "out.json")
    assert set(report["thresholds"][str(ckpt)].values()) == {threshold}
    record = report["exams"][0]
    calls = {c: 1 / (1 + np.exp(-v)) >= threshold for c, v in record["logits"].items()}
    assert record["called"] == calls


@pytest.mark.parametrize("codes", [[1, 3, 3, 3], [3, 3, 3, 2]], ids=["train", "val"])
def test_train_and_val_exams_and_another_class_order_are_refused(
    base, tmp_path: Path, codes: list[int]
) -> None:
    ckpt = write_checkpoint(tmp_path / "m.pt", base, split=split_of(base, codes))
    with pytest.raises(ValueError, match="train or val"):
        explain_model.main([*arguments(base, ckpt), "--device", "cpu"])
    reordered = variant(base, tmp_path / "order.h5", classes=CLASS_NAMES[::-1])
    with pytest.raises(ValueError, match="does not match"):
        explain_model.main([*arguments(reordered, ckpt), "--device", "cpu"])


def test_baseline_refuses_evaluated_held_out_or_unrelated_exams(base, tmp_path: Path) -> None:
    def dataset(name: str, prefix: str, last: str | None = None) -> GraphFile:
        ids = [f"{prefix}{i}" for i in range(3)] + [last or f"{prefix}3"]
        return variant(base, tmp_path / name, ids=ids, code100=True)

    evaluated = dataset("eval.h5", "E")
    overlap = dataset("overlap.h5", "E", last="Z3")
    ckpt = write_checkpoint(tmp_path / "m.pt", overlap, split=split_of(overlap, [1, 1, 1, 2]))
    argv = [*arguments(evaluated, ckpt, analyses="ig"), "--device", "cpu"]
    for baseline, message in (
        (evaluated, "leak"),
        (base, "held-out"),
        (dataset("other.h5", "X"), "not the training file"),
        (overlap, "shares"),
    ):
        with pytest.raises(ValueError, match=message):
            explain_model.main([*argv, "--ig-baseline-dataset", str(baseline.path)])


def test_resume_drops_a_half_written_line_and_refuses_another_run(base, tmp_path: Path) -> None:
    ckpts = [write_checkpoint(tmp_path / f"s{s}.pt", base, seed=s) for s in (0, 1)]
    options: dict[str, Any] = {
        "analyses": "rhythm,region_shapley",
        "bootstrap_resamples": 50,
        "rate_bpms": "90,120",
        "include_negatives": True,
    }
    common = [*arguments(base, *ckpts, **options), "--device", "cpu"]
    full = run([*common, "--limit", "3"], tmp_path / "full.json")
    crossings = full["aggregate"]["rhythm"]["rate_crossings"]
    assert crossings["SB"]["negative"]["uniform_rate"]["crossing"] is None

    jsonl = tmp_path / "run.jsonl"
    stream = ["--records-jsonl", str(jsonl)]
    assert explain_model.main([*common, "--limit", "2", *stream]) == 0
    with jsonl.open("a", encoding="utf-8") as fh:
        fh.write(f'{{"exam_id":"{base.exam_ids[2]}","seed_index":0,"truncated":')
    window = ["--exam-start", "0", "--exam-end", "3", *stream, "--resume"]
    resumed = run([*common, *window], tmp_path / "resumed.json")
    assert (resumed["n_exams"], resumed["n_records"]) == (3, 6)
    assert resumed["aggregate"] == full["aggregate"]

    swapped = [*arguments(base, *ckpts[::-1], **options), "--device", "cpu", "--limit", "3"]
    with pytest.raises(ValueError, match="other \\['ckpts'\\]"):
        explain_model.main([*swapped, *stream, "--resume"])


def test_an_empty_region_is_undefined_not_a_zero_leader(base, tmp_path: Path, delineator) -> None:
    delineator(no_pr=True)
    ckpt = write_checkpoint(tmp_path / "m.pt", base)
    argv = arguments(
        base,
        ckpt,
        limit=2,
        include_negatives=True,
        analyses="region_shapley",
        delineation="prominence",
        availability="per_region",
    )
    report = run(argv, tmp_path / "out.json")
    for record in report["exams"]:
        for entry in record["region_shapley"]["prominence:per_region"].values():
            assert (entry["error"], entry["empty_regions"]) == ("empty_region_mask", ["pr"])
    summary = report["aggregate"]["regional"]["prominence:per_region"]["1dAVb"]["negative"]
    assert summary["n_undefined"] == summary["n_verdicts"] == summary["empty_region_counts"]["pr"]
    assert summary["n_correct"] == summary["expected_leads_correct"] == 0
