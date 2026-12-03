from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pytest

from cli.qa import main as qa_main
from dataset.qa import validate_dataset
from tests.fixtures.synthetic_graph_hdf5 import build_tiny_hdf5

pytestmark = pytest.mark.integration

# The fixture holds 18 graphs of 8 nodes and 8 edges each, so graph G owns
# node and edge rows 8 * G to 8 * G + 7.
G = 7
FIRST = 8 * G


def _set(name, index, value):
    def mutate(f):
        f[name][index] = value

    return mutate


def _shift(name, index, delta):
    def mutate(f):
        f[name][index] += delta

    return mutate


def _replace(name, transform):
    def mutate(f):
        data = f[name][...]
        del f[name]
        f.create_dataset(name, data=transform(data))

    return mutate


def _drop_exam_one(f):
    owner = f["graph_exam_index"][...]
    owner[owner == 1] = 2
    f["graph_exam_index"][...] = owner


def _reverse_edge(f):
    f["edge_index"][:, FIRST] = f["edge_index"][:, FIRST][::-1]


def _swap_nodes(f):
    for name in ("node_original_sample", "node_t"):
        f[name][FIRST + 1 : FIRST + 3] = f[name][FIRST + 1 : FIRST + 3][::-1]


CORRUPTIONS = {
    "missing dataset": (lambda f: f.__delitem__("node_t"), "missing required datasets"),
    "wrong dtype": (_replace("graph_lead", lambda d: d.astype(np.int32)), "graph_lead dtype"),
    "stored edge_attr": (
        lambda f: f.create_dataset("edge_attr", data=np.zeros((1, 2))),
        "edge_attr",
    ),
    "short node axis": (
        _replace("node_original_sample", lambda d: d[:-1]),
        "node_original_sample shape",
    ),
    "short graph axis": (
        _replace("graph_start_sample", lambda d: d[:-1]),
        "graph_start_sample shape",
    ),
    "attr disagrees with config_json": (
        lambda f: f.attrs.__setitem__("sampling_rate", 250),
        "sampling_rate",
    ),
    "non-binary label": (_set("exam_labels", (0, 0), 2), "exam_labels"),
    "label width": (_replace("exam_labels", lambda d: d[:, :-1]), "exam_labels shape"),
    "duplicate exam_id": (_set("exam_id", 1, "E001"), "exam_id 'E001' appears more than once"),
    "exam index out of range": (_set("graph_exam_index", -1, 3), r"outside \[0, 3\)"),
    "exam without graphs": (_drop_exam_one, "cover every exam"),
    "node pointer total": (_shift("graph_node_ptr", -1, -1), "graph_node_ptr spans"),
    "empty graph": (
        _set("graph_node_ptr", G + 1, FIRST),
        f"graph {G}: graph_node_ptr does not strictly increase",
    ),
    "edge pointer decreases": (
        _set("graph_edge_ptr", G + 1, FIRST - 1),
        f"graph {G}: graph_edge_ptr decreases",
    ),
    "reduced node count": (
        _shift("graph_reduced_num_nodes", G, 1),
        f"graph {G}: graph_reduced_num_nodes",
    ),
    "edge leaves its graph": (
        _set("edge_index", (1, FIRST), 8),
        f"graph {G}: edge_index is not graph-local",
    ),
    "edge with src >= dst": (_reverse_edge, f"graph {G}: edge_index is not graph-local"),
    "node_t off formula": (_shift("node_t", FIRST + 3, 0.01), f"graph {G}: node_t differs"),
    "node_t NaN": (_set("node_t", FIRST + 3, np.nan), f"graph {G}: node_t differs"),
    "node_t decreases": (_swap_nodes, f"graph {G}: node_t does not strictly increase"),
    "node_x infinite": (_set("node_x", (FIRST + 3, 0), np.inf), f"graph {G}: node_x"),
}


def _corrupt(tmp_path: Path, name: str) -> Path:
    path = Path(build_tiny_hdf5(tmp_path))
    mutate, _ = CORRUPTIONS[name]
    with h5py.File(path, "r+") as f:
        mutate(f)
    return path


@pytest.mark.parametrize("workers", (1, 2))
def test_clean_file_passes(tmp_path, workers):
    validate_dataset(Path(build_tiny_hdf5(tmp_path)), workers=workers)


@pytest.mark.parametrize("name", CORRUPTIONS)
def test_corruption_fails(tmp_path, name):
    path = _corrupt(tmp_path, name)
    with pytest.raises(ValueError, match=CORRUPTIONS[name][1]):
        validate_dataset(path)


def test_worker_pool_reports_violation(tmp_path):
    path = _corrupt(tmp_path, "node_x infinite")
    with pytest.raises(ValueError, match=CORRUPTIONS["node_x infinite"][1]):
        validate_dataset(path, workers=2)


def test_cli_exit_code(tmp_path):
    clean = Path(build_tiny_hdf5(tmp_path / "clean"))
    corrupt = _corrupt(tmp_path / "corrupt", "node_t NaN")
    assert qa_main(["--h5", str(clean), "--workers", "1"]) == 0
    assert qa_main(["--h5", str(corrupt), "--workers", "1"]) == 1
