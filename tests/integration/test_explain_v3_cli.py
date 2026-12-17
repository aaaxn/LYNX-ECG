from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pytest
import torch
from torch.optim.lr_scheduler import ReduceLROnPlateau

from config.train_models import SubgraphRepresentationConfig
from dataset.raw_signal import ExamSignal
from explain.delineation import BeatDelineation, ExamDelineation
from explain.timeline import ExamTimeline
from models.hier_model import LynxECGModel
from tests.fixtures.synthetic_graph_hdf5 import write_current_hdf5
from tests.unit.fixtures import OTHER_FILE_SPLIT_RECORD
from training.checkpoint import save_checkpoint
from training.hdf5_meta import read_hdf5_meta
from training.splits import PART_TRAIN, PART_VAL, SplitRecord, exam_id_order, exam_ids_sha256

pytestmark = pytest.mark.integration

NAMES = ("1dAVb", "RBBB", "LBBB", "SB", "AF", "ST")
ALL_TEN = (
    "attention",
    "ig",
    "node_time",
    "region_shapley",
    "rhythm",
    "segment_sweep",
    "lead_shapley",
    "lead_interactions",
    "faithfulness",
    "pathways",
)


def _split_for(h5: Path) -> SplitRecord:
    ids = np.asarray(read_hdf5_meta(h5).exam_ids)
    order = exam_id_order(ids)
    part = np.full(ids.size, PART_TRAIN, dtype=np.uint8)
    if ids.size > 1:
        part[-1] = PART_VAL
    return SplitRecord(
        name="split_patient_free",
        sorted_exam_ids_sha256=exam_ids_sha256(ids[order]),
        part=part,
    )


def _write_ckpt(
    path: Path,
    h5: Path,
    *,
    seed: int = 0,
    threshold: float = 0.5,
    split_record: SplitRecord = OTHER_FILE_SPLIT_RECORD,
) -> Path:
    torch.manual_seed(seed)
    model = LynxECGModel(
        num_classes=6,
        num_leads=2,
        hidden_channels=16,
        beat_encoder_layers=1,
        beat_encoder_mlp_hidden=32,
        beat_encoder_heads=2,
        axial_layers=1,
        axial_lead_layers=1,
        axial_heads=2,
    )
    opt = torch.optim.AdamW(model.parameters())
    save_checkpoint(
        path,
        model=model,
        optimizer=opt,
        scheduler=ReduceLROnPlateau(opt, mode="max"),
        epoch=1,
        metric_dict={"f1/macro": 0.5},
        thresholds=np.full(6, threshold),
        class_names=list(NAMES),
        dataset_fingerprint=read_hdf5_meta(h5).fingerprint,
        subgraph_representation=SubgraphRepresentationConfig(),
        split_record=split_record,
    )
    return path


def _dataset(
    tmp_path: Path,
    n_exams: int,
    name: str = "code.h5",
    *,
    dataset_source: str | None = None,
    id_prefix: str | None = None,
) -> Path:
    path = write_current_hdf5(
        tmp_path / name, n_exams=n_exams, label_names=NAMES, n_beats=3, graph_leads=(0, 1)
    )
    if dataset_source is not None or id_prefix is not None:
        source_specs = {
            "code100": ("wfdb", None, 500),
            "codetest": ("raw_400hz", 400, 500),
            "ptbxl": ("500hz", 500, None),
        }
        with h5py.File(path, "r+") as h5:
            if dataset_source is not None:
                h5.attrs["dataset_source"] = dataset_source
                if "config_json" in h5.attrs:
                    cfg = json.loads(
                        h5.attrs["config_json"].decode("utf-8")
                        if isinstance(h5.attrs["config_json"], bytes)
                        else str(h5.attrs["config_json"])
                    )
                    cfg["dataset_source"] = dataset_source
                    if dataset_source in source_specs:
                        variant, fs_in, fs_target = source_specs[dataset_source]
                        cfg["source_variant"] = variant
                        cfg["sampling_rate"] = fs_in
                        cfg["resample_to_hz"] = fs_target
                        h5.attrs["source_variant"] = variant
                        if fs_in is None:
                            if "source_sampling_rate" in h5.attrs:
                                del h5.attrs["source_sampling_rate"]
                        else:
                            h5.attrs["source_sampling_rate"] = fs_in
                            if "exam_source_sampling_rate" in h5:
                                h5["exam_source_sampling_rate"][:] = fs_in
                    h5.attrs["config_json"] = json.dumps(cfg)
            if id_prefix is not None:
                ids = np.array([f"{id_prefix}{i}" for i in range(n_exams)], dtype="S16")
                del h5["exam_id"]
                h5.create_dataset("exam_id", data=ids)
    return path


def test_explain_v3_cli_runs_all_ten_analyses(tmp_path: Path) -> None:
    from explain_v3 import ALL_ANALYSES
    from explain_v3 import main as explain_main

    assert ALL_ANALYSES == ALL_TEN
    h5 = _dataset(tmp_path, 2)
    ckpt = _write_ckpt(tmp_path / "v3.pt", h5)
    out = tmp_path / "explain.json"
    argv = ["--ckpt", str(ckpt), "--dataset", str(h5), "--limit", "1", "--ig-steps", "4"]
    argv += ["--device", "cpu", "--bootstrap-resamples", "100", "--output", str(out)]
    assert explain_main(argv) == 0
    report = json.loads(out.read_text())
    for key in (
        "n_exams",
        "max_timeline_logit_parity",
        "max_lead_factorization_gap",
        "mean_ig_completeness_gap",
        "mean_node_time_completeness_gap",
        "exams",
    ):
        assert key in report
    assert report["n_exams"] == 1
    assert report["max_timeline_logit_parity"] < 1e-4
    assert report["max_lead_factorization_gap"] < 1e-4
    rec = report["exams"][0]
    assert set(rec) >= set(ALL_TEN)
    assert rec["mask_variants"] == ["fixed"]
    assert report["mean_ig_completeness_gap"] is not None
    assert report["mean_node_time_completeness_gap"] is not None

    rhythm = rec["rhythm"]
    assert set(rhythm) >= {"shuffled", "template", "template_rr", "equalize_rr"}
    assert {f"uniform_rate_{b}bpm" for b in (40, 50, 60, 80, 100, 120)} <= set(rhythm)
    assert not any(k.startswith("interval_preserving_rate") for k in rhythm)
    for entry in rhythm.values():
        assert {"feasible", "unchanged_fraction", "achieved_bpm"} <= set(entry)

    sweep = rec["segment_sweep"]["fixed"]
    assert set(sweep) == {f"{s}_x{f:g}" for s in ("pr", "qrs", "t") for f in (0.75, 1.25, 1.5)}

    target = rec["positive_classes"][0]
    game = rec["region_shapley"]["fixed"][target]
    assert {"contributions_logit", "factorial_effects", "pair_interactions_logit"} <= set(game)
    assert set(game["states"]) == {
        "intact",
        "pr",
        "qrs",
        "t",
        "pr+qrs",
        "pr+t",
        "qrs+t",
        "pr+qrs+t",
    }
    assert "empty_window_fractions" in game["states"]["pr"]

    lead = rec["lead_shapley"]
    assert lead["n_factorization_coalitions"] >= 2
    assert target in lead["single_lead_sufficient"]
    assert {"canonical", "rbbb"} <= set(rec["lead_interactions"])
    assert "pairs_logit" in rec["lead_interactions"]["canonical"]
    assert "pairs_logit" not in rec["lead_interactions"]["rbbb"]
    assert "spearman_rho" in rec["faithfulness"]["lead"][target]
    assert "spearman_rho" in rec["faithfulness"]["lead_transformer"][target]
    assert "fixed" in rec["faithfulness"]["regional"]
    assert set(rec["pathways"]["readout_branches"]) == {
        "early_pr",
        "normal_pr",
        "qrs",
        "st_t",
        "gate",
        "max",
    }
    assert len(rec["pathways"]["pathways"]) == 5
    assert set(rec["pathways"]["rhythm_swaps"]) == {"global_rhythm", "beat_timing_and_rhythm"}
    assert "regional" in rec["node_time"][target]
    assert "regional_gate_region_lift" in rec["attention"]

    agg = report["aggregate"]
    assert set(agg) >= {
        "regional",
        "rhythm",
        "lead_single_lead_sufficiency",
        "faithfulness",
        "pathways",
    }
    assert "lead_transformer" in agg["faithfulness"]


def _fake_signal(_h5: Any, exam_idx: int) -> ExamSignal:
    return ExamSignal(
        exam_id=str(exam_idx),
        signal=np.zeros((12, 3000), dtype=np.float32),
        sampling_rate=500,
        dataset_source="code15",
        source_variant="synthetic",
    )


def _fake_delineate(
    _signal: np.ndarray, _fs: int, timeline: ExamTimeline, *, exam_id: str = ""
) -> ExamDelineation:
    beats = []
    for b in timeline.beats:
        r = int(b.r_peak)
        t_ok = b.index != 2
        beats.append(
            BeatDelineation(
                lead=b.lead,
                beat_index=b.index,
                start_sample=int(b.start),
                end_sample=int(b.end),
                r_peak_sample=r,
                p_onset=r - 80,
                qrs_onset=r - 25,
                qrs_offset=r + 25,
                t_onset=r + 75 if t_ok else None,
                t_offset=r + 200 if t_ok else None,
                pr_available=True,
                qrs_available=True,
                t_available=t_ok,
                complete=t_ok,
                failures=(),
            )
        )
    return ExamDelineation(exam_id=exam_id, sampling_rate=500, beats=tuple(beats))


def test_explain_v3_cli_multi_seed_tiers_and_aggregate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import explain_v3

    monkeypatch.setattr(explain_v3, "load_preprocessed_exam_signal", _fake_signal)
    monkeypatch.setattr(explain_v3, "delineate_exam", _fake_delineate)
    h5 = _dataset(tmp_path, 4, dataset_source="codetest", id_prefix="CT")
    train_h5 = _dataset(tmp_path, 3, name="train.h5", dataset_source="code100", id_prefix="TR")
    split = _split_for(train_h5)
    c0 = _write_ckpt(tmp_path / "s0.pt", train_h5, seed=0, threshold=0.3, split_record=split)
    c1 = _write_ckpt(tmp_path / "s1.pt", train_h5, seed=1, threshold=0.3, split_record=split)
    out = tmp_path / "explain.json"
    jsonl = tmp_path / "records.jsonl"
    argv = ["--ckpt", str(c0), "--ckpt", str(c1), "--dataset", str(h5), "--limit", "4"]
    argv += ["--ig-steps", "4", "--device", "cpu", "--threshold-mode", "fixed05"]
    argv += ["--delineation", "both", "--availability", "both", "--include-negatives"]
    argv += ["--ig-baseline-dataset", str(train_h5), "--bootstrap-resamples", "100"]
    argv += ["--rate-bpms", "50,80,120", "--segment-factors", "1.25"]
    argv += ["--records-jsonl", str(jsonl), "--output", str(out)]
    assert explain_v3.main(argv) == 0

    report = json.loads(out.read_text())
    assert "exams" not in report
    assert report["records_jsonl"] == str(jsonl)
    lines = [json.loads(line) for line in jsonl.read_text().splitlines() if line.strip()]
    assert "_meta" in lines[0]
    records = lines[1:]
    assert report["n_seeds"] == 2 and report["n_exams"] == 4 and report["n_records"] == 8
    assert len(records) == 8
    assert report["ckpts"] == [str(c0), str(c1)]
    assert report["threshold_mode"] == "fixed05"
    assert all(set(t.values()) == {0.5} for t in report["thresholds"].values())
    assert report["n_delineation_failures"] == 0
    assert report["ig_baseline_train_part_only"] is True
    assert report["max_timeline_logit_parity"] < 1e-4

    assert explain_v3.main([*argv, "--resume"]) == 0
    assert len([line for line in jsonl.read_text().splitlines() if line.strip()]) == 9

    variants = {
        "fixed",
        "prominence:beat_complete",
        "prominence:per_region",
        "fixed_common:beat_complete",
        "fixed_common:per_region",
    }
    for rec in records:
        assert set(rec["mask_variants"]) == variants
        assert rec["delineation"]["complete_fraction"] == pytest.approx(2 / 3)
        assert {"interval_preserving_rate_50bpm", "uniform_rate_120bpm"} <= set(rec["rhythm"])
        assert set(rec["segment_sweep"]) == {"fixed", "prominence"}
        for cls_entry in rec["ig"].values():
            assert "feature_median" in cls_entry
        roles = {e["role"] for e in rec["region_shapley"]["fixed"].values()}
        assert "negative" in roles
    by_seed = {r["seed_index"]: r["logits"] for r in records if r["exam_idx"] == 0}
    assert by_seed[0] != by_seed[1]

    agg = report["aggregate"]
    assert agg["n_seeds"] == 2 and agg["n_exams"] == 4
    regional = agg["regional"]
    assert variants <= set(regional)
    for per_class in regional.values():
        for roles in per_class.values():
            for role, summary in roles.items():
                assert summary["direction"] == ("rule_out" if role == "negative" else "positive")
                assert summary["n_verdicts"] == 2 * summary["n_exams"]
                assert summary["n_undefined"] == 0
                assert summary["empty_region_counts"] == {"pr": 0, "qrs": 0, "t": 0}
                assert 0 <= summary["strict_all_seed_exams"] <= summary["n_exams"]
                assert set(summary["shapley_median_iqr"]) == {"pr", "qrs", "t"}
    assert set(regional["fixed"]["1dAVb"]) == {"positive", "negative"}
    assert regional["fixed"]["1dAVb"]["positive"]["expected_region"] == "pr"

    crossings = agg["rhythm"]["rate_crossings"]
    assert set(crossings) == {"SB", "ST"}
    assert set(crossings["SB"]) == {"positive", "negative"}
    sb_neg = crossings["SB"]["negative"]["uniform_rate"]
    assert sb_neg["direction"] == "falling" and sb_neg["bpms"] == [50.0, 80.0, 120.0]
    assert sb_neg["n_exams"] == 3
    assert len(sb_neg["curve"]) == 3
    assert crossings["ST"]["negative"]["uniform_rate"]["direction"] == "rising"
    for cohorts in crossings.values():
        for kinds in cohorts.values():
            for entry in kinds.values():
                c = entry["crossing"]
                assert c is None or (c["lo"] is None or c["lo"] <= c["point"] <= c["hi"])

    retention = agg["rhythm"]["sequence_retention"]
    assert set(retention) == {"1dAVb", "RBBB", "LBBB", "SB"}
    assert set(retention["SB"]) == {"shuffled", "template", "template_rr", "equalize_rr"}
    assert set(agg["lead_single_lead_sufficiency"]) == {"1dAVb", "RBBB", "LBBB", "SB"}
    spearman = agg["faithfulness"]["lead"]["spearman_rho"]
    assert spearman is None or spearman["n_exams"] <= 4
    assert "intra_beat" in agg["faithfulness"]["regional"]["fixed"]
    assert set(agg["pathways"]) == {"readout_branches", "pathways", "rhythm_swaps"}
    qrs_rbbb = agg["pathways"]["readout_branches"]["qrs"]["RBBB"]
    assert qrs_rbbb["n_exams"] == 1 and qrs_rbbb["lo"] <= qrs_rbbb["point"] <= qrs_rbbb["hi"]


def test_explain_v3_cli_threshold_modes(tmp_path: Path) -> None:
    from explain_v3 import main as explain_main

    h5 = _dataset(tmp_path, 2)
    ckpt = _write_ckpt(tmp_path / "v3.pt", h5, threshold=0.3)
    base = ["--ckpt", str(ckpt), "--dataset", str(h5), "--limit", "1"]
    base += ["--analyses", "attention", "--device", "cpu"]
    for mode, expected in (("ckpt", 0.3), ("fixed05", 0.5)):
        out = tmp_path / f"{mode}.json"
        assert explain_main([*base, "--threshold-mode", mode, "--output", str(out)]) == 0
        report = json.loads(out.read_text())
        assert set(report["thresholds"][str(ckpt)].values()) == {expected}
        rec = report["exams"][0]
        probs = {c: 1 / (1 + np.exp(-v)) for c, v in rec["logits"].items()}
        assert rec["called"] == {c: bool(p >= expected) for c, p in probs.items()}


def test_explain_v3_cli_ckpt_accepts_repeated_and_listed_paths() -> None:
    from explain_v3 import _parse_args

    common = ["--dataset", "d.h5"]
    repeated = _parse_args(["--ckpt", "a.pt", "--ckpt", "b.pt", *common])
    listed = _parse_args(["--ckpt", "a.pt", "b.pt", *common])
    mixed = _parse_args(["--ckpt", "a.pt", "b.pt", "--ckpt", "c.pt", *common])
    assert repeated.ckpt == listed.ckpt == [Path("a.pt"), Path("b.pt")]
    assert mixed.ckpt == [Path("a.pt"), Path("b.pt"), Path("c.pt")]
    assert repeated.threshold_mode == "ckpt" and repeated.delineation == "fixed"
    assert repeated.rate_bpms == (40.0, 50.0, 60.0, 80.0, 100.0, 120.0)
    assert repeated.segment_factors == (0.75, 1.25, 1.5)
    assert repeated.bootstrap_resamples == 2000 and repeated.seed == 0


def test_explain_v3_cli_refuses_baseline_from_evaluated_or_heldout_dataset(
    tmp_path: Path,
) -> None:
    from explain_v3 import main as explain_main

    eval_h5 = _dataset(tmp_path, 4, name="eval.h5", dataset_source="code100", id_prefix="E")
    heldout_h5 = _dataset(tmp_path, 3, name="ptbxl.h5", dataset_source="ptbxl", id_prefix="P")
    overlap_h5 = _dataset(tmp_path, 3, name="overlap.h5", dataset_source="code100", id_prefix="E")
    unmatched_h5 = _dataset(tmp_path, 3, name="other.h5", dataset_source="code100", id_prefix="X")
    ckpt = _write_ckpt(tmp_path / "v3.pt", overlap_h5, split_record=_split_for(overlap_h5))
    argv = ["--ckpt", str(ckpt), "--dataset", str(eval_h5), "--analyses", "ig", "--device", "cpu"]

    with pytest.raises(ValueError, match="leak"):
        explain_main([*argv, "--ig-baseline-dataset", str(eval_h5)])
    with pytest.raises(ValueError, match="held-out"):
        explain_main([*argv, "--ig-baseline-dataset", str(heldout_h5)])
    with pytest.raises(ValueError, match="provenance"):
        explain_main([*argv, "--ig-baseline-dataset", str(unmatched_h5)])
    with pytest.raises(ValueError, match="shares"):
        explain_main([*argv, "--ig-baseline-dataset", str(overlap_h5)])


def test_explain_v3_cli_resume_truncates_partial_line_validates_meta_and_respects_window(
    tmp_path: Path,
) -> None:
    from explain_v3 import main as explain_main

    h5 = _dataset(tmp_path, 3, dataset_source="codetest", id_prefix="CT")
    c0 = _write_ckpt(tmp_path / "s0.pt", h5, seed=0)
    c1 = _write_ckpt(tmp_path / "s1.pt", h5, seed=1)
    jsonl = tmp_path / "run.jsonl"
    out_full = tmp_path / "full.json"
    out_res = tmp_path / "resumed.json"
    common = ["--ckpt", str(c0), "--ckpt", str(c1), "--dataset", str(h5)]
    common += ["--analyses", "rhythm,region_shapley", "--device", "cpu"]
    common += ["--bootstrap-resamples", "50", "--rate-bpms", "90,120", "--include-negatives"]

    assert explain_main([*common, "--limit", "3", "--output", str(out_full)]) == 0
    full_report = json.loads(out_full.read_text())
    assert (
        full_report["aggregate"]["rhythm"]["rate_crossings"]["SB"]["negative"]["uniform_rate"][
            "crossing"
        ]
        is None
    )

    assert explain_main([*common, "--limit", "2", "--records-jsonl", str(jsonl)]) == 0
    with jsonl.open("a", encoding="utf-8") as fh:
        fh.write('{"exam_id":"CT2","seed_index":0,"truncated":')
    assert (
        explain_main(
            [
                *common,
                "--exam-start",
                "0",
                "--exam-end",
                "3",
                "--records-jsonl",
                str(jsonl),
                "--resume",
                "--output",
                str(out_res),
            ]
        )
        == 0
    )
    res_report = json.loads(out_res.read_text())
    assert res_report["n_exams"] == 3 and res_report["n_records"] == 6
    assert res_report["aggregate"] == full_report["aggregate"]

    swapped = ["--ckpt", str(c1), "--ckpt", str(c0), "--dataset", str(h5)]
    swapped += ["--analyses", "rhythm,region_shapley", "--device", "cpu"]
    swapped += ["--bootstrap-resamples", "50", "--rate-bpms", "90,120", "--include-negatives"]
    with pytest.raises(ValueError, match="mismatch"):
        explain_main([*swapped, "--limit", "3", "--records-jsonl", str(jsonl), "--resume"])


def test_explain_v3_cli_single_empty_region_mask_is_undefined_not_zero_leader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import explain_v3

    from explain.delineation import BeatDelineation, ExamDelineation

    def _no_pr_delineate(
        _signal: np.ndarray, _fs: int, timeline: ExamTimeline, *, exam_id: str = ""
    ) -> ExamDelineation:
        beats = []
        for b in timeline.beats:
            r = int(b.r_peak)
            beats.append(
                BeatDelineation(
                    lead=b.lead,
                    beat_index=b.index,
                    start_sample=int(b.start),
                    end_sample=int(b.end),
                    r_peak_sample=r,
                    p_onset=None,
                    qrs_onset=r - 25,
                    qrs_offset=r + 25,
                    t_onset=r + 75,
                    t_offset=r + 200,
                    pr_available=False,
                    qrs_available=True,
                    t_available=True,
                    complete=False,
                    failures=("missing_p",),
                )
            )
        return ExamDelineation(exam_id=exam_id, sampling_rate=500, beats=tuple(beats))

    monkeypatch.setattr(explain_v3, "load_preprocessed_exam_signal", _fake_signal)
    monkeypatch.setattr(explain_v3, "delineate_exam", _no_pr_delineate)
    h5 = _dataset(tmp_path, 2, dataset_source="codetest", id_prefix="AF")
    ckpt = _write_ckpt(tmp_path / "s0.pt", h5, seed=0)
    out = tmp_path / "no_pr.json"
    argv = ["--ckpt", str(ckpt), "--dataset", str(h5), "--limit", "2", "--device", "cpu"]
    argv += ["--analyses", "region_shapley", "--delineation", "prominence"]
    argv += ["--availability", "per_region", "--include-negatives", "--output", str(out)]
    assert explain_v3.main(argv) == 0
    report = json.loads(out.read_text())
    for rec in report["exams"]:
        for entry in rec["region_shapley"]["prominence:per_region"].values():
            assert entry["error"] == "empty_region_mask"
            assert entry["empty_regions"] == ["pr"]
    summary = report["aggregate"]["regional"]["prominence:per_region"]["1dAVb"]["negative"]
    assert summary["n_undefined"] == summary["n_verdicts"] > 0
    assert summary["n_correct"] == 0
    assert summary["expected_leads_correct"] == 0
    assert summary["empty_region_counts"]["pr"] == summary["n_verdicts"]
