from __future__ import annotations

import json

import h5py
import numpy as np
import pytest

from dataset.hdf5_writer import BULK_CHUNK_ROWS, BULK_DATASETS, BulkColumn, DatasetWriter
from dataset.labels import LabelContractError
from dataset.pipeline import encode_block
from dataset.schema import DATASET_SPECS, STORAGE_FORMAT_COMPACT_V2
from tests.fixtures.synthetic_graph_hdf5 import (
    PTBXL_LABEL_NAMES,
    PTBXL_LABEL_TAXONOMY,
    make_compact_exam,
    make_exam_metadata,
    tiny_dataset_config,
    write_exams,
)

pytestmark = pytest.mark.integration


def test_writer_rejects_invalid_label_definition_before_file_creation(tmp_path):
    path = tmp_path / "invalid-definition.h5"
    with pytest.raises(LabelContractError, match=r"writer.*label"):
        DatasetWriter(
            path,
            config=tiny_dataset_config(),
            label_taxonomy="",
            label_names=PTBXL_LABEL_NAMES,
            created_by_version="test",
        )
    assert not path.exists()


def test_writer_multiple_exams_layout_and_required_attrs(tmp_path):
    cfg = tiny_dataset_config(graph_leads=(0, 1))
    out = tmp_path / "multi.h5"
    exams = [
        (
            make_exam_metadata(
                eid, i % 5, 1, label_names=PTBXL_LABEL_NAMES, label_taxonomy=PTBXL_LABEL_TAXONOMY
            ),
            make_compact_exam(exam_id=eid, n_leads=2, n_beats=3, n_nodes=8),
        )
        for i, eid in enumerate(("100", "200", "300"))
    ]
    write_exams(out, cfg, exams)

    with h5py.File(out, "r") as f:
        assert int(f["exam_id"].shape[0]) == 3
        np.testing.assert_array_equal(f["exam_beat_ptr"][:], [0, 3, 6, 9])
        np.testing.assert_array_equal(f["exam_graph_ptr"][:], [0, 6, 12, 18])
        assert int(f["exam_node_ptr"][-1]) == int(f["node_t_sample"].shape[0])
        assert set(f.keys()) == {spec.name for spec in DATASET_SPECS}
        assert str(f.attrs["storage_format"]) == STORAGE_FORMAT_COMPACT_V2
        assert str(f.attrs["segmentation_mode"]) == "global_vcg"
        assert str(f.attrs["edge_ordering"]) == "src_lt_dst"


def test_writer_lzf_vs_uncompressed_bitwise_identical(tmp_path):
    exams = [
        (
            make_exam_metadata(
                eid, 0, 1, label_names=PTBXL_LABEL_NAMES, label_taxonomy=PTBXL_LABEL_TAXONOMY
            ),
            make_compact_exam(exam_id=eid, n_leads=2, n_beats=3, n_nodes=12),
        )
        for eid in ("1", "2", "3")
    ]
    raw_cfg = tiny_dataset_config()
    raw_cfg = raw_cfg.model_copy(
        update={"build": raw_cfg.build.model_copy(update={"compression": "none"})}
    )
    lzf_cfg = raw_cfg.model_copy(
        update={"build": raw_cfg.build.model_copy(update={"compression": "lzf"})}
    )
    raw_path, lzf_path = tmp_path / "raw.h5", tmp_path / "lzf.h5"
    write_exams(raw_path, raw_cfg, exams)
    write_exams(lzf_path, lzf_cfg, exams)

    with h5py.File(raw_path, "r") as raw, h5py.File(lzf_path, "r") as lzf:
        assert set(raw.keys()) == set(lzf.keys())
        for name in raw:
            np.testing.assert_array_equal(
                np.asarray(raw[name]), np.asarray(lzf[name]), err_msg=name
            )
        for bulk in BULK_DATASETS:
            assert lzf[bulk].compression == "lzf" and lzf[bulk].shuffle is True
            assert raw[bulk].compression is None
        raw_cfg_j = json.loads(str(raw.attrs["config_json"]))
        lzf_cfg_j = json.loads(str(lzf.attrs["config_json"]))
        assert raw_cfg_j["build"].pop("compression") == "none"
        assert lzf_cfg_j["build"].pop("compression") == "lzf"
        assert raw_cfg_j == lzf_cfg_j


def test_encode_block_keeps_full_chunks_in_order(tmp_path):
    n_full = 2 * BULK_CHUNK_ROWS
    data = np.arange(n_full + 100, dtype=np.uint16)
    block = tmp_path / "block"
    block.mkdir()
    carries = {name: np.empty((0,), dtype=np.uint16) for name in BULK_DATASETS}
    carries["node_t_sample"] = data[:50]
    np.save(block / "node_t_sample.npy", data[50:])
    sizes, masks = encode_block(block, carries, "lzf")["node_t_sample"]

    path = tmp_path / "out.h5"
    with h5py.File(path, "w") as f:
        ds = f.create_dataset(
            "node_t_sample",
            shape=(0,),
            maxshape=(None,),
            dtype=np.uint16,
            chunks=(BULK_CHUNK_ROWS,),
            compression="lzf",
            shuffle=True,
        )
        column = BulkColumn(ds, 0, "lzf")
        column.n_rows = n_full
        column.write((block / "node_t_sample.chunks").read_bytes(), sizes, masks)
    with h5py.File(path, "r") as f:
        np.testing.assert_array_equal(f["node_t_sample"][:], data[:n_full])
    assert sizes.size == 2
