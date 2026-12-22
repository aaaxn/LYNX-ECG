from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pytest

from lynx_ecg.cli.qa import main as qa_main
from lynx_ecg.data.hdf5_writer import BULK_DATASETS, DatasetWriter
from lynx_ecg.data.qa import validate_dataset
from tests.fixtures.synthetic_graph_hdf5 import (
    PTBXL_LABEL_NAMES,
    PTBXL_LABEL_TAXONOMY,
    build_tiny_hdf5,
    make_compact_exam,
    make_exam_metadata,
    tiny_dataset_config,
    write_exams,
)

pytestmark = pytest.mark.integration


def _replace(name, fn):
    def mutate(f):
        data = f[name][...]
        del f[name]
        f.create_dataset(name, data=fn(data))

    return mutate


CORRUPTIONS = {
    "missing dataset": (lambda f: f.__delitem__("node_y_q"), "missing required datasets"),
    "wrong dtype": (_replace("node_y_q", lambda d: d.astype(np.int32)), "node_y_q dtype"),
    "short node axis": (_replace("node_y_q", lambda d: d[:-1]), "node_y_q shape"),
    "short beat axis": (_replace("beat_start", lambda d: d[:-1]), "beat_end shape"),
    "attr drift": (lambda f: f.attrs.__setitem__("sampling_rate", 250), "sampling_rate"),
    "target_nodes drift": (lambda f: f.attrs.__setitem__("target_nodes", 99), "target_nodes"),
    "non-binary label": (lambda f: f["exam_labels"].__setitem__((0, 0), 2), "exam_labels"),
    "label width": (_replace("exam_labels", lambda d: d[:, :-1]), "exam_labels shape"),
    "duplicate exam_id": (lambda f: f["exam_id"].__setitem__(1, "E001"), "appears more than once"),
    "empty beat range": (
        lambda f: f["exam_beat_ptr"].__setitem__(1, f["exam_beat_ptr"][0]),
        "strictly increase",
    ),
    "invalid lead mask": (lambda f: f["exam_lead_mask"].__setitem__(0, 1 << 5), "outside 2 leads"),
    "non-positive scale": (lambda f: f["exam_scale"].__setitem__(0, 0.0), "not positive finite"),
    "polarity mismatch": (
        lambda f: f["exam_lead_polarity"].__setitem__((0, 0), 0),
        "exam_lead_polarity mismatch",
    ),
    "beat gap": (
        lambda f: f["beat_start"].__setitem__(1, int(f["beat_start"][1]) + 5),
        "not gapless",
    ),
    "rpeak out of beat": (
        lambda f: f["beat_rpeak"].__setitem__(0, int(f["beat_rpeak"][0]) + 1000),
        "beat_rpeak is outside",
    ),
    "node_t non-monotonic": (
        lambda f: f["node_t_sample"].__setitem__(1, f["node_t_sample"][0]),
        "strictly increase",
    ),
    "wrong edge count": (
        lambda f: f["exam_n_edges"].__setitem__(0, int(f["exam_n_edges"][0]) + 1),
        "exam_n_edges",
    ),
}


@pytest.mark.parametrize("name", CORRUPTIONS)
def test_corruption_fails(tmp_path: Path, name: str) -> None:
    path = Path(build_tiny_hdf5(tmp_path))
    with h5py.File(path, "r+") as f:
        CORRUPTIONS[name][0](f)
    with pytest.raises(ValueError, match=CORRUPTIONS[name][1]):
        validate_dataset(path)


def test_clean_worker_pool_cli_exit_codes_and_writer_compression(tmp_path: Path) -> None:
    clean = Path(build_tiny_hdf5(tmp_path / "clean"))
    validate_dataset(clean, workers=2)
    assert qa_main(["--h5", str(clean), "--workers", "1"]) == 0
    with h5py.File(clean, "r+") as f:
        f["node_t_sample"][1] = f["node_t_sample"][0]
    with pytest.raises(ValueError, match="strictly increase"):
        validate_dataset(clean, workers=2)
    assert qa_main(["--h5", str(clean), "--workers", "1"]) == 1

    bad, cfg = tmp_path / "bad.h5", tiny_dataset_config()
    with pytest.raises(ValueError, match=r"writer.*label"):
        DatasetWriter(
            bad,
            config=cfg,
            label_taxonomy="",
            label_names=PTBXL_LABEL_NAMES,
            created_by_version="t",
        )
    assert not bad.exists()
    lbl = {"label_names": PTBXL_LABEL_NAMES, "label_taxonomy": PTBXL_LABEL_TAXONOMY}
    exams = [
        (make_exam_metadata(e, i, 1, **lbl), make_compact_exam(exam_id=e))
        for i, e in enumerate(("1", "2"))
    ]
    raw_cfg = cfg.model_copy(update={"build": cfg.build.model_copy(update={"compression": "none"})})
    raw_p, lzf_p = (
        write_exams(tmp_path / "raw.h5", raw_cfg, exams),
        write_exams(tmp_path / "lzf.h5", cfg, exams),
    )
    with h5py.File(raw_p, "r") as raw, h5py.File(lzf_p, "r") as lzf:
        for name in raw:
            np.testing.assert_array_equal(
                np.asarray(raw[name]), np.asarray(lzf[name]), err_msg=name
            )
        for bulk in BULK_DATASETS:
            assert (
                lzf[bulk].compression == "lzf"
                and lzf[bulk].shuffle
                and raw[bulk].compression is None
            )
