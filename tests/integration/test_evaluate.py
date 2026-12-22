"""``evaluate``, the prediction loop and the efficiency report on tiny exams."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch
from efficiency_eval import main as efficiency_main

from lynx_ecg.cli.evaluate import main
from lynx_ecg.evaluation.efficiency import count_parameters, graph_reduction_stats, measure_flops
from lynx_ecg.evaluation.metrics import PRIMARY_METRICS, compute_metrics
from lynx_ecg.evaluation.predict import evaluate, open_checkpoint, predict
from lynx_ecg.training.dataset import exam_loader
from lynx_ecg.training.graph_file import GraphFile
from tests.fixtures.training import (
    CHAIN,
    CLASS_NAMES,
    CPU,
    split_of,
    tiny_model,
    whole_dataset,
    write_checkpoint,
    write_graph_file,
)

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def file(tmp_path_factory) -> GraphFile:
    return write_graph_file(tmp_path_factory.mktemp("evaluate") / "exams.h5", n_exams=18)


def _evaluate(checkpoint: Path, file: GraphFile, *args: str) -> dict:
    report = checkpoint.with_suffix(".json")
    common = ["--ckpt", str(checkpoint), "--dataset", str(file.path), "--device", "cpu"]
    assert main([*common, "--num-workers", "0", "--output", str(report), *args]) == 0
    return json.loads(report.read_text())


def test_the_report_has_the_metrics_of_the_model(tmp_path: Path, file: GraphFile) -> None:
    path = write_checkpoint(tmp_path / "a.pt", file, representation=CHAIN, threshold=0.4)
    inputs = whole_dataset(file, CHAIN).__getitems__(range(18)).model_inputs(CPU)
    with torch.no_grad():
        probs = tiny_model().eval()(**inputs).logits.double().sigmoid().numpy()
    for args, threshold in (([], 0.4), (["--threshold-mode", "fixed"], 0.5)):
        report = _evaluate(path, file, "--batch-size", "5", *args)
        assert report["threshold"] == [threshold] * 6 and report["num_exams"] == 18
        expected = compute_metrics(file.labels, probs, np.full(6, threshold), CLASS_NAMES)
        for name, value in expected.items():
            assert report["metrics"][name] == pytest.approx(value, abs=1e-6), name


def test_only_held_out_exams_are_scored(tmp_path: Path, file: GraphFile) -> None:
    split = split_of(file, [1] * 6 + [2] * 6 + [3] * 6)
    path = write_checkpoint(tmp_path / "a.pt", file, split=split)
    report = _evaluate(path, file, "--test-part")
    assert (report["num_exams"], report["test_part"], report["split"]) == (6, True, split.name)
    ids = tmp_path / "ids.txt"
    ids.write_text("\n".join(file.exam_ids[12:16]) + "\n")
    assert _evaluate(path, file, "--exam-ids", str(ids))["num_exams"] == 4
    with pytest.raises(ValueError, match="12 selected exams are train or val exams"):
        _evaluate(path, file)
    ids.write_text("T12\nT99\n")
    with pytest.raises(ValueError, match="not in"):
        _evaluate(path, file, "--exam-ids", str(ids))
    for threshold in ("1.5", "nan"):
        with pytest.raises(SystemExit):
            _evaluate(path, file, "--threshold-mode", "fixed", "--threshold", threshold)


def test_a_file_with_other_classes_is_refused(tmp_path: Path, file: GraphFile) -> None:
    path = write_checkpoint(tmp_path / "a.pt", file)
    swapped = write_graph_file(tmp_path / "b.h5", label_names=CLASS_NAMES[::-1])
    with pytest.raises(ValueError, match="class_names"):
        open_checkpoint(path, swapped.path, CPU)


def test_no_positive_exam_gives_no_report(tmp_path: Path) -> None:
    path = write_graph_file(tmp_path / "negative.h5", n_exams=3).path
    with h5py.File(path, "r+") as h5:
        h5["exam_labels"][:] = 0
    file = GraphFile.read(path)
    with pytest.raises(ValueError, match="do not define"):
        _evaluate(write_checkpoint(tmp_path / "a.pt", file), file)


def test_predict_keeps_the_mode_and_evaluate_tunes_on_its_exams(file: GraphFile) -> None:
    model, dataset = tiny_model().train(), whole_dataset(file)
    loader = exam_loader(dataset, CPU, num_workers=0, batch_size=7)
    predictions = predict(model, loader, CPU, "test")
    assert model.training and np.array_equal(predictions.labels, file.labels)
    logits, labels = (torch.from_numpy(a).double() for a in (predictions.logits, file.labels))
    loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, labels)
    assert predictions.loss == pytest.approx(float(loss), rel=1e-6)
    tuned = evaluate(model, loader, CPU, CLASS_NAMES).metrics
    fixed = evaluate(model, loader, CPU, CLASS_NAMES, thresholds=np.full(6, 0.5)).metrics
    assert all(tuned[f"f1/{name}"] >= fixed[f"f1/{name}"] for name in CLASS_NAMES)
    assert [tuned[m] for m in PRIMARY_METRICS[1:]] == [fixed[m] for m in PRIMARY_METRICS[1:]]


def test_predict_frees_the_shared_memory_of_each_batch(file: GraphFile, monkeypatch) -> None:
    held = []
    real_cat = torch.cat

    def cat(tensors, *args, **kwargs):
        held.extend(t.untyped_storage().nbytes() - t.nbytes for t in tensors)
        return real_cat(tensors, *args, **kwargs)

    model, loader = tiny_model(), exam_loader(whole_dataset(file), CPU, num_workers=1, batch_size=6)
    monkeypatch.setattr(torch, "cat", cat)
    predict(model, loader, CPU, "test")
    assert held and max(held[-4:]) == 0


def test_efficiency_report(tmp_path: Path, file: GraphFile, monkeypatch) -> None:
    dataset, model = whole_dataset(file, CHAIN), tiny_model()
    stats = graph_reduction_stats(dataset)
    assert (stats["n_exams"], stats["n_graphs"]) == (18, 108)
    # A beat of 701 samples at 500 Hz, reduced to 11 nodes in a chain of 10 edges.
    assert stats["original_nodes_per_beat"]["mean"] == 701
    assert stats["reduced_nodes_per_beat"]["mean"] == file.graph_nodes.mean()
    assert stats["retained_fraction_native"]["mean"] == pytest.approx(file.graph_nodes.mean() / 701)
    assert stats["edges_per_beat"]["mean"] == file.graph_nodes.mean() - 1
    assert stats["nodes_per_exam"]["mean"] == np.diff(file.node_ptr).mean()
    counts = count_parameters(model)
    assert counts["total"] == sum(counts["submodules"].values())
    assert measure_flops(model, dataset, 2)["mean_flops"] > counts["total"]

    path = write_checkpoint(tmp_path / "a.pt", file, representation=CHAIN)
    output = tmp_path / "efficiency.json"
    args = ["--ckpt", str(path), "--dataset", str(file.path), "--output", str(output)]
    monkeypatch.setattr(sys, "argv", ["efficiency", *args, "--device", "cpu", "--n-exams", "2"])
    efficiency_main()
    results = json.loads(output.read_text())["results"]
    assert results["graph_reduction"] == stats and results["parameters"] == counts
    assert results["latency"]["n_exams_measured"] == 2 and results["latency"]["mean_ms"] > 0
