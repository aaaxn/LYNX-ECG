from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pytest

from cli.qa import main as qa_main
from dataset.qa import validate_dataset
from tests.fixtures.synthetic_graph_hdf5 import build_tiny_hdf5

pytestmark = pytest.mark.integration


def _set(name, index, value):
    return lambda f: f[name].__setitem__(index, value)


def _shift(name, index, delta):
    def mutate(f):
        f[name][index] = type(f[name][index])(int(f[name][index]) + delta)

    return mutate


def _replace(name, transform):
    def mutate(f):
        data = f[name][...]
        del f[name]
        f.create_dataset(name, data=transform(data))

    return mutate


CORRUPTIONS = {
    "missing dataset": (lambda f: f.__delitem__("node_y_q"), "missing required datasets"),
    "wrong dtype": (_replace("node_y_q", lambda d: d.astype(np.int32)), "node_y_q dtype"),
    "short node axis": (_replace("node_y_q", lambda d: d[:-1]), "node_y_q shape"),
    "short beat axis": (_replace("beat_start", lambda d: d[:-1]), "beat_end shape"),
    "attr disagrees with config_json": (
        lambda f: f.attrs.__setitem__("sampling_rate", 250),
        "sampling_rate",
    ),
    "non-binary label": (_set("exam_labels", (0, 0), 2), "exam_labels"),
    "label width": (_replace("exam_labels", lambda d: d[:, :-1]), "exam_labels shape"),
    "duplicate exam_id": (_set("exam_id", 1, "E001"), "exam_id 'E001' appears more than once"),
    "empty beat range": (
        lambda f: f["exam_beat_ptr"].__setitem__(1, f["exam_beat_ptr"][0]),
        "exam_beat_ptr does not strictly increase",
    ),
    "invalid lead mask bit": (_set("exam_lead_mask", 0, 1 << 5), "outside 2 leads"),
    "non-positive scale": (_set("exam_scale", 0, 0.0), "not positive finite"),
    "polarity mismatch": (_set("exam_lead_polarity", (0, 0), 0), "exam_lead_polarity mismatch"),
    "beat gap": (_shift("beat_start", 1, 5), "not gapless"),
    "rpeak out of beat": (_shift("beat_rpeak", 0, 1000), "beat_rpeak is outside"),
    "node_t non-monotonic": (
        lambda f: f["node_t_sample"].__setitem__(1, f["node_t_sample"][0]),
        "strictly increase",
    ),
    "wrong edge count": (_shift("exam_n_edges", 0, 1), "exam_n_edges"),
}


def _corrupt(tmp_path: Path, name: str) -> Path:
    path = Path(build_tiny_hdf5(tmp_path))
    with h5py.File(path, "r+") as f:
        CORRUPTIONS[name][0](f)
    return path


@pytest.mark.parametrize("workers", (1, 2))
def test_clean_file_passes(tmp_path: Path, workers: int) -> None:
    validate_dataset(Path(build_tiny_hdf5(tmp_path)), workers=workers)


@pytest.mark.parametrize("name", CORRUPTIONS)
def test_corruption_fails(tmp_path: Path, name: str) -> None:
    with pytest.raises(ValueError, match=CORRUPTIONS[name][1]):
        validate_dataset(_corrupt(tmp_path, name))


def test_worker_pool_and_cli_exit_codes(tmp_path: Path) -> None:
    clean = Path(build_tiny_hdf5(tmp_path / "clean"))
    corrupt = _corrupt(tmp_path / "corrupt", "node_t non-monotonic")
    with pytest.raises(ValueError, match="strictly increase"):
        validate_dataset(corrupt, workers=2)
    assert qa_main(["--h5", str(clean), "--workers", "1"]) == 0
    assert qa_main(["--h5", str(corrupt), "--workers", "1"]) == 1
