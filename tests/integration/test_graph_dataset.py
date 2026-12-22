"""The graph file and the loader against a plain Python reading of the same HDF5."""

from __future__ import annotations

import json
import math
import pickle
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch

from lynx_ecg.config.training import AugmentConfig, ModelConfig, SubgraphRepresentationConfig
from lynx_ecg.model.lynx import BEAT_FEATURE_NAMES
from lynx_ecg.training.dataset import ExamGraphDataset, exam_loader
from lynx_ecg.training.graph_file import GraphFile
from lynx_ecg.training.splits import resolve_split
from tests.fixtures.row_order import write_permuted_hdf5
from tests.fixtures.synthetic_graph_hdf5 import (
    make_compact_exam,
    make_exam_metadata,
    tiny_dataset_config,
    write_exams,
)
from tests.fixtures.training import CHAIN, CPU, DUAL, tiny_model, whole_dataset, write_graph_file
from tests.integration.test_training import write_preset

pytestmark = pytest.mark.integration

# Exams with other numbers of beats and nodes, and with the first or the second lead absent.
SHAPES = [(3, 12, 0b11), (1, 12, 0b11), (2, 7, 0b10), (4, 9, 0b01), (3, 300, 0b11)]


@pytest.fixture(scope="module")
def file(tmp_path_factory) -> GraphFile:
    exams = [
        (
            make_exam_metadata(f"E{i}", i % 2, i, label_names=("A", "B"), label_taxonomy="test"),
            make_compact_exam(exam_id=f"E{i}", n_beats=beats, n_nodes=nodes, lead_mask=mask),
        )
        for i, (beats, nodes, mask) in enumerate(SHAPES)
    ]
    path = tmp_path_factory.mktemp("graphs") / "exams.h5"
    return GraphFile.read(write_exams(path, tiny_dataset_config(), exams))


def _connected(t: list[int], y: list[int], i: int, j: int, adjacency: str) -> bool:
    """Whether all nodes between ``i`` and ``j`` are below the line that joins them, or above."""
    if j == i + 1 or adjacency == "temporal_chain":
        return j == i + 1
    above = [(y[k] - y[i]) * (t[j] - t[i]) - (y[j] - y[i]) * (t[k] - t[i]) for k in range(i + 1, j)]
    if adjacency == "upper_visibility":
        return max(above) < 0
    return max(above) < 0 or min(above) > 0


def _beat_features(r: list[float], b: int, span: float, polarity: int, samples: int) -> dict:
    before = r[b] - r[b - 1] if b else 0.0
    after = r[b + 1] - r[b] if b + 1 < len(r) else 0.0
    gaps = [gap for gap in (before, after) if gap]
    return {
        "rr_prev": before,
        "rr_next": after,
        "beat_span": span,
        "log_rr_ratio": math.log(after / before) if len(gaps) == 2 else 0.0,
        "hr_local": 0.6 / (sum(gaps) / len(gaps)) if gaps else 0.0,
        "t_center": r[b] / 10,
        "first": b == 0 and len(r) > 1,
        "last": b == len(r) - 1 and len(r) > 1,
        "only": len(r) == 1,
        "rpeak_polarity": polarity,
        "log_original_nodes": math.log(samples),
    }


def _read_plainly(path: Path, exams: list[int], representation) -> dict[str, torch.Tensor]:
    out: dict[str, list] = {name: [] for name in ("x", "node_rpeak_t", "subgraph_node_batch")}
    out |= {name: [] for name in ("edge_index", "edge_attr", "subgraph_lead", "subgraph_exam")}
    out |= {name: [] for name in ("beat_feat", "beat_rpeak_t")}
    with h5py.File(path) as h5:
        rate = int(h5.attrs["sampling_rate"])
        for position, exam in enumerate(exams):
            beats = range(h5["exam_beat_ptr"][exam], h5["exam_beat_ptr"][exam + 1])
            node = int(h5["exam_node_ptr"][exam])
            graph = int(h5["exam_graph_ptr"][exam])
            r = [int(h5["beat_rpeak"][b]) / rate for b in beats]
            leads = [lead for lead in (0, 1) if h5["exam_lead_mask"][exam] >> lead & 1]
            for lead in leads:
                for b, beat in enumerate(beats):
                    count = int(h5["graph_n_nodes"][graph])
                    t = h5["node_t_sample"][node : node + count].tolist()
                    y = h5["node_y_q"][node : node + count].tolist()
                    graph, node = graph + 1, node + count
                    start, end = int(h5["beat_start"][beat]), int(h5["beat_end"][beat])
                    first = len(out["x"])
                    for i in range(count):
                        out["x"].append([y[i] / 256, t[i] / (end - start)])
                        out["node_rpeak_t"].append(t[i] / rate - (r[b] - start / rate))
                        out["subgraph_node_batch"].append(len(out["subgraph_lead"]))
                        for j in range(i + 1, count):
                            if _connected(t, y, i, j, representation.adjacency):
                                gaps = [(t[j] - t[i]) / rate, (y[j] - y[i]) / 256]
                                zero = representation.edge_attributes == "zero"
                                out["edge_index"].append([first + i, first + j])
                                out["edge_attr"].append([0, 0] if zero else gaps)
                    samples = end - start + 1
                    polarity = int(h5["exam_lead_polarity"][exam, lead])
                    row = _beat_features(r, b, samples / rate, polarity, samples)
                    out["beat_feat"].append([row[name] for name in BEAT_FEATURE_NAMES])
                    out["beat_rpeak_t"].append(r[b])
                    out["subgraph_lead"].append(lead)
                    out["subgraph_exam"].append(position)
    tensors = {name: torch.tensor(values) for name, values in out.items()}
    return tensors | {"edge_index": tensors["edge_index"].T}


@pytest.mark.parametrize("edge_attributes", ["derived", "zero"])
@pytest.mark.parametrize("adjacency", ["dual_visibility", "upper_visibility", "temporal_chain"])
def test_batches_equal_a_plain_reading(file: GraphFile, adjacency, edge_attributes) -> None:
    representation = SubgraphRepresentationConfig(
        adjacency=adjacency, edge_attributes=edge_attributes
    )
    dataset = whole_dataset(file, representation)
    for exams in ([0, 1, 2, 3, 4], [4, 0], [2], [3, 1, 2]):
        batch = dataset.__getitems__(exams)
        inputs = batch.model_inputs(CPU)
        for name, expected in _read_plainly(file.path, exams, representation).items():
            got = inputs[name].double()
            torch.testing.assert_close(got, expected.double(), rtol=1e-6, atol=1e-6, msg=name)
        assert np.array_equal(batch.y, file.labels[exams])
        assert inputs["batch_size"] == len(exams)
        assert inputs["max_lead_beats"] == max(SHAPES[exam][0] for exam in exams)
        assert inputs["max_beat_nodes"] == int(batch.graph_nodes.max())
    counts = [dataset.__getitems__([exam]).edges.size(1) for exam in range(len(SHAPES))]
    if adjacency != "dual_visibility":
        assert file.edges_per_exam(adjacency).tolist() == counts


def test_loader_workers_give_the_batches_of_the_main_process(file: GraphFile) -> None:
    dataset, order = whole_dataset(file), [3, 0, 4, 2, 1]
    batches = [
        list(exam_loader(dataset, CPU, num_workers=workers, batch_size=2, sampler=order))
        for workers in (0, 2)
    ]
    direct = [dataset.__getitems__(order[at : at + 2]) for at in (0, 2, 4)]
    for here, worker, expected in zip(*batches, direct, strict=True):
        for name, value in expected._tensors().items():
            assert torch.equal(getattr(here, name), value), name
            assert torch.equal(getattr(worker, name), value), name
        assert worker.zero_edge_attr == expected.zero_edge_attr
    assert len(pickle.loads(pickle.dumps(dataset))) == 5


def test_augmentation_drops_leads_and_scales_the_amplitude(file: GraphFile) -> None:
    exams = np.array([0, 2, 4] * 40)
    augment = AugmentConfig(lead_dropout_p=1.0, amplitude_scale=(2.0, 3.0))
    plain = ExamGraphDataset(file, exams, DUAL).__getitems__(range(120))
    changed = ExamGraphDataset(file, exams, DUAL, augment).__getitems__(range(120))
    # Exam 2 has one lead, which must stay. The other two lose one of their two leads.
    assert changed.exam_graphs.tolist() == [3, 2, 3] * 40
    assert set(changed.graph_lead.tolist()) == {0, 1}
    kept = np.repeat(np.arange(120), changed.exam_graphs)
    inputs, original = changed.model_inputs(CPU), plain.model_inputs(CPU)
    for exam in (0, 1, 2, 119):
        lead = int(changed.graph_lead[np.flatnonzero(kept == exam)[0]])
        of_exam = inputs["subgraph_exam"][inputs["subgraph_node_batch"]] == exam
        graph = original["subgraph_node_batch"]
        same = (original["subgraph_exam"] == exam) & (original["subgraph_lead"] == lead)
        ratio = inputs["x"][of_exam, 0] / original["x"][same[graph], 0]
        assert ratio.min() >= 2 and ratio.max() <= 3 and ratio.std() < 1e-5
        assert torch.equal(inputs["x"][of_exam, 1], original["x"][same[graph], 1])


def test_bad_node_times_are_refused_when_the_exam_is_read(tmp_path: Path) -> None:
    file = write_graph_file(tmp_path / "exams.h5", n_exams=3)
    with h5py.File(file.path, "r+") as h5:
        first = int(file.node_ptr[1])
        h5["node_t_sample"][first + 1] = h5["node_t_sample"][first]
    dataset = whole_dataset(file)
    dataset.__getitems__([0, 2])
    with pytest.raises(ValueError, match=r"bad node times in exams .*T1"):
        dataset.__getitems__([0, 1])


@pytest.mark.parametrize("split", ["split_normal", "split_patient_free"])
def test_the_row_order_of_the_file_changes_nothing(tmp_path: Path, split: str) -> None:
    file = write_graph_file(tmp_path / "a.h5", n_exams=60, label_names=("A", "B"))
    order = np.random.default_rng(0).permutation(60)
    moved = GraphFile.read(write_permuted_hdf5(file.path, tmp_path / "b.h5", order))
    assert moved.exam_ids.tolist() != file.exam_ids.tolist()
    preset = write_preset(tmp_path, file, split=split)[1]
    splits = [resolve_split(preset, each)[0] for each in (file, moved)]
    assert splits[0] == splits[1]
    for part in ("train", "val", "test"):
        exams = [s.part(part, each) for s, each in zip(splits, (file, moved), strict=True)]
        assert file.exam_ids[exams[0]].tolist() == moved.exam_ids[exams[1]].tolist()
        batches = [
            ExamGraphDataset(each, chosen, DUAL).__getitems__(range(4))
            for each, chosen in zip((file, moved), exams, strict=True)
        ]
        assert torch.equal(batches[0].x, batches[1].x) and torch.equal(batches[0].y, batches[1].y)


def _replace(h5: h5py.File, name: str, values: np.ndarray) -> None:
    del h5[name]
    h5.create_dataset(name, data=values)


def _drop_config_field(h5: h5py.File) -> None:
    config = json.loads(str(h5.attrs["config_json"]))
    del config["graph"]["x_axis"]
    h5.attrs["config_json"] = json.dumps(config)


@pytest.mark.parametrize(
    ("damage", "message"),
    [
        (lambda h5: h5["exam_labels"].write_direct(np.full((3, 6), 2, np.uint8)), "0 or 1"),
        (lambda h5: h5.attrs.update({"exam_label_names": list("AABCDE")}), "unique"),
        (lambda h5: h5.attrs.update({"exam_label_taxonomy": ""}), "taxonomy"),
        (lambda h5: _replace(h5, "exam_labels", h5["exam_labels"][:-1]), "exam_labels shape"),
        (lambda h5: _replace(h5, "node_y_q", h5["node_y_q"][:].astype("i4")), "node_y_q dtype"),
        (lambda h5: h5.create_dataset("edge_attr", data=np.zeros(1)), "unexpected dataset"),
        (lambda h5: h5.attrs.update({"target_nodes": 999}), "target_nodes"),
        (lambda h5: h5["graph_n_nodes"].write_direct(np.ones(18, np.uint16)), "1 to 1 nodes"),
        (lambda h5: h5["exam_lead_mask"].write_direct(np.ones(3, np.uint16)), "one graph per"),
        (_drop_config_field, "config_json"),
    ],
)
def test_damaged_files_are_refused(tmp_path: Path, damage, message: str) -> None:
    path = write_graph_file(tmp_path / "exams.h5", n_exams=3).path
    with h5py.File(path, "r+") as h5:
        damage(h5)
    with pytest.raises(ValueError, match=message):
        GraphFile.read(path)


def test_files_built_in_another_way_are_refused(tmp_path: Path, file: GraphFile) -> None:
    file.require_same_data(file.fingerprint, "itself")
    for options, field in (
        ({"sampling_rate": 100}, "sampling_rate"),
        ({"target_nodes": 20}, "node_reduction"),
        ({"label_names": ("B", "A")}, "class_names"),
        ({"graph_leads": (0,)}, "num_leads"),
    ):
        options = {"label_names": ("A", "B")} | options
        other = write_graph_file(tmp_path / f"{field}.h5", n_exams=2, **options)
        with pytest.raises(ValueError, match=field):
            other.require_same_data(file.fingerprint, "the checkpoint")
    file.require_model_inputs(ModelConfig())
    for model in (ModelConfig(in_channels=3), ModelConfig(edge_dim=1)):
        with pytest.raises(ValueError, match="do not match the node features"):
            file.require_model_inputs(model)


def test_the_model_reads_both_representations(file: GraphFile) -> None:
    for representation in (DUAL, CHAIN):
        inputs = whole_dataset(file, representation).__getitems__(range(5)).model_inputs(CPU)
        assert tiny_model()(**inputs).logits.isfinite().all()
