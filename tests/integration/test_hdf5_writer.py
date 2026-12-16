from __future__ import annotations

import json
import zlib

import h5py
import numpy as np
import pytest

from config.models import DatasetConfig
from dataset.hdf5_writer import (
    BULK_CHUNK_ROWS,
    BULK_DATASETS,
    BulkColumn,
    DatasetWriter,
    DeferredPayloadFile,
    encode_chunks,
)
from dataset.labels import LabelContractError
from dataset.pipeline import encode_block, place_block
from dataset.records import ExamMetadata
from dataset.schema import DATASET_SPECS
from tests.fixtures.synthetic_graph_hdf5 import GraphRecord, write_exams

pytestmark = pytest.mark.integration


def _config(
    graph_leads=(0, 1),
    method="uniform",
    target_nodes=30,
    edge_attr_names=("delta_t", "delta_y"),
    node_features=("amplitude", "t_norm_beat"),
    temporal_edges=(),
    include_edge_type=False,
) -> DatasetConfig:
    payload = {
        "dataset_source": "ptbxl",
        "source_variant": "500hz",
        "sampling_rate": 500,
        "graph_leads": list(graph_leads),
        "node_features": list(node_features),
        "node_reduction": {"method": method, method: {"target_nodes": target_nodes}}
        if method != "none"
        else {"method": "none"},
        "graph": {
            "type": "natural",
            "edge_attr_names": list(edge_attr_names),
            "temporal_edges": list(temporal_edges),
            "include_edge_type": include_edge_type,
        },
    }
    return DatasetConfig.model_validate(payload)


def _make_graph(
    *,
    exam_id: str,
    lead: int,
    beat_index: int,
    start: int,
    end: int,
    rpeak: int,
    n_nodes: int,
    sampling_rate: int = 500,
    boundary_type: int = 0,
    rpeak_polarity: int = 1,
) -> GraphRecord:
    rng = np.random.default_rng(seed=zlib.crc32(f"{exam_id}:{lead}:{beat_index}".encode()))
    sample_indices = np.linspace(start, end, n_nodes).round().astype(np.int64)
    sample_indices[0] = start
    sample_indices[-1] = end
    closest = int(np.argmin(np.abs(sample_indices - rpeak)))
    sample_indices[closest] = rpeak
    sample_indices = np.sort(np.unique(sample_indices))
    if sample_indices.size != n_nodes:
        n_nodes = sample_indices.size

    node_t = ((sample_indices - start) / float(sampling_rate)).astype(np.float32)
    amplitude = rng.standard_normal(n_nodes).astype(np.float32)
    t_norm = node_t / max(float(node_t[-1]), 1e-12)
    node_x = np.column_stack([amplitude, t_norm]).astype(np.float32)

    edges = [(i, i + 1) for i in range(n_nodes - 1)]
    edges.append((0, n_nodes - 1))
    edges_arr = np.asarray(edges, dtype=np.int64)
    src = np.minimum(edges_arr[:, 0], edges_arr[:, 1])
    dst = np.maximum(edges_arr[:, 0], edges_arr[:, 1])
    edge_index = np.column_stack([src, dst]).T

    return GraphRecord(
        exam_id=exam_id,
        lead=lead,
        beat_index=beat_index,
        boundary_type=boundary_type,
        start_sample=start,
        end_sample=end,
        r_peak_sample=rpeak,
        rpeak_polarity=rpeak_polarity,
        original_num_nodes=end - start + 1,
        node_x=node_x,
        node_t=node_t,
        node_original_sample=sample_indices.astype(np.int64),
        edge_index=edge_index,
    )


def _fake_metadata(exam_id: str, num_label_classes: int = 5) -> ExamMetadata:
    labels = np.zeros(num_label_classes, dtype=np.uint8)
    labels[0] = 1
    return ExamMetadata(
        exam_id=exam_id,
        patient_id=f"patient_{exam_id}",
        strat_fold=1,
        labels=labels,
        label_names=("NORM", "MI", "STTC", "CD", "HYP")[:num_label_classes],
        label_taxonomy="ptbxl_superclass_v1.0.3",
        source_sampling_rate=500,
    )


def test_writer_rejects_invalid_global_label_definition_before_file_creation(tmp_path):
    path = tmp_path / "invalid-definition.h5"

    with pytest.raises(LabelContractError, match=r"writer.*label"):
        DatasetWriter(
            path,
            config=_config(),
            label_taxonomy="",
            label_names=("NORM", "MI", "STTC", "CD", "HYP"),
            created_by_version="test",
        )

    assert not path.exists()


def test_writer_multiple_exams_multiple_leads(tmp_path):
    cfg = _config(graph_leads=(0, 1))
    out = tmp_path / "multi.h5"
    exams = []
    for exam_id in ("100", "200", "300"):
        graphs = []
        for lead in (0, 1):
            for beat in range(3):
                start = 200 + beat * 700
                end = start + 600
                rpeak = start + 300
                graphs.append(
                    _make_graph(
                        exam_id=exam_id,
                        lead=lead,
                        beat_index=beat,
                        start=start,
                        end=end,
                        rpeak=rpeak,
                        n_nodes=30,
                        boundary_type=1 if beat == 0 else (2 if beat == 2 else 0),
                    )
                )
        exams.append((_fake_metadata(exam_id), graphs))
    write_exams(out, cfg, exams)

    with h5py.File(out, "r") as f:
        assert int(f["exam_id"].shape[0]) == 3
        np.testing.assert_array_equal(f["graph_exam_index"][:], np.repeat([0, 1, 2], 6))
        np.testing.assert_array_equal(f["graph_lead"][:], np.tile([0, 0, 0, 1, 1, 1], 3))
        np.testing.assert_array_equal(np.diff(f["graph_node_ptr"][:]), np.full(18, 30))
        assert int(f["graph_node_ptr"][-1]) == int(f["node_x"].shape[0])
        assert int(f["graph_edge_ptr"][-1]) == int(f["edge_index"].shape[1])
        spec_names = {spec.name for spec in DATASET_SPECS}
        unknown = [name for name in f if name not in spec_names or "super" in name]
        assert not unknown, (
            f"{unknown} is not in DATASET_SPECS. The HDF5 stores beat graphs only, and the "
            "loader builds the supergraph at load time."
        )


def test_writer_attrs_contain_required_fields(tmp_path):
    cfg = _config()
    out = tmp_path / "attrs.h5"
    graph = _make_graph(exam_id="1", lead=0, beat_index=0, start=0, end=499, rpeak=250, n_nodes=20)
    write_exams(out, cfg, [(_fake_metadata("1"), [graph])])
    with h5py.File(out, "r") as f:
        for required in (
            "created_by_version",
            "created_at",
            "dataset_source",
            "source_variant",
            "sampling_rate",
            "source_sampling_rate",
            "segmentation_mode",
            "node_reduction_method",
            "graph_type",
            "graph_x_axis",
            "graph_leads",
            "node_feature_names",
            "edge_attr_names",
            "edge_ordering",
            "exam_label_taxonomy",
            "exam_label_names",
            "config_json",
            "rpeak_detection_method",
            "rpeak_polarity_mode",
        ):
            assert required in f.attrs, f"missing attr: {required}"
        assert str(f.attrs["edge_ordering"]) == "src_lt_dst"
        assert str(f.attrs["segmentation_mode"]) == "per_lead"


def test_writer_round_trip_data_integrity(tmp_path):
    cfg = _config()
    out = tmp_path / "integrity.h5"
    g = _make_graph(
        exam_id="42",
        lead=1,
        beat_index=2,
        start=500,
        end=1200,
        rpeak=850,
        n_nodes=20,
    )
    write_exams(out, cfg, [(_fake_metadata("42"), [g])])

    with h5py.File(out, "r") as f:
        np.testing.assert_array_equal(np.asarray(f["node_original_sample"]), g.node_original_sample)
        np.testing.assert_allclose(np.asarray(f["node_x"]), g.node_x, rtol=0)
        np.testing.assert_allclose(np.asarray(f["node_t"]), g.node_t, rtol=0)
        assert np.dtype(f["edge_index"].dtype) == np.dtype(np.int16)
        np.testing.assert_array_equal(np.asarray(f["edge_index"]).astype(np.int64), g.edge_index)
        assert int(f["graph_start_sample"][0]) == g.start_sample
        assert int(f["graph_end_sample"][0]) == g.end_sample
        assert int(f["graph_r_peak_sample"][0]) == g.r_peak_sample
        assert int(f["graph_boundary_type"][0]) == g.boundary_type
        assert int(f["graph_rpeak_polarity"][0]) == g.rpeak_polarity


def _write_three_exams(out_path, *, compression: str) -> None:
    config = _config()
    config = config.model_copy(
        update={"build": config.build.model_copy(update={"compression": compression})}
    )
    exams = [
        (
            _fake_metadata(exam_id),
            [
                _make_graph(
                    exam_id=exam_id,
                    lead=lead,
                    beat_index=b,
                    start=500 * b,
                    end=500 * b + 499,
                    rpeak=500 * b + 250,
                    n_nodes=25,
                )
                for lead in (0, 1)
                for b in range(3)
            ],
        )
        for exam_id in ("1", "2", "3")
    ]
    write_exams(out_path, config, exams)


def test_writer_lzf_compression_identical_values_smaller_bulk(tmp_path):
    raw_path = tmp_path / "raw.h5"
    lzf_path = tmp_path / "lzf.h5"
    _write_three_exams(raw_path, compression="none")
    _write_three_exams(lzf_path, compression="lzf")

    with h5py.File(raw_path, "r") as raw, h5py.File(lzf_path, "r") as lzf:
        assert set(raw.keys()) == set(lzf.keys())
        for name in raw:
            np.testing.assert_array_equal(
                np.asarray(raw[name]), np.asarray(lzf[name]), err_msg=name
            )
        raw_attrs = {k: v for k, v in raw.attrs.items()}
        lzf_attrs = {k: v for k, v in lzf.attrs.items()}
        assert set(raw_attrs) == set(lzf_attrs)
        for k in raw_attrs:
            if k == "created_at":
                continue
            if k == "config_json":
                raw_cfg = json.loads(str(raw_attrs[k]))
                lzf_cfg = json.loads(str(lzf_attrs[k]))
                assert raw_cfg["build"].pop("compression") == "none"
                assert lzf_cfg["build"].pop("compression") == "lzf"
                assert raw_cfg == lzf_cfg
                continue
            np.testing.assert_array_equal(raw_attrs[k], lzf_attrs[k], err_msg=k)

        for bulk in ("node_x", "node_t", "node_original_sample", "edge_index"):
            assert lzf[bulk].compression == "lzf", bulk
            assert lzf[bulk].shuffle is True, bulk
            assert raw[bulk].compression is None, bulk
        for hot in ("exam_id", "exam_labels", "graph_exam_index", "graph_lead"):
            assert lzf[hot].compression is None, hot


def test_deferred_payloads_read_back_after_place_block(tmp_path):
    rng = np.random.default_rng(3)
    n_rows = 3 * BULK_CHUNK_ROWS
    data = rng.normal(size=(n_rows, 2)).astype(np.float32)
    data[BULK_CHUNK_ROWS : 2 * BULK_CHUNK_ROWS] = 0
    payloads, sizes, masks = encode_chunks(data, axis=0, compression="lzf")
    block = tmp_path / "block"
    block.mkdir()
    (block / "node_x.chunks").write_bytes(payloads)
    table = rng.integers(0, 1 << 40, size=50_000)

    path = tmp_path / "out.h5"
    payload_file = DeferredPayloadFile(path)
    with h5py.File(payload_file, "w") as f:
        ds = f.create_dataset(
            "node_x",
            shape=(0, 2),
            maxshape=(None, 2),
            dtype=np.float32,
            chunks=(BULK_CHUNK_ROWS, 2),
            compression="lzf",
            shuffle=True,
        )
        column = BulkColumn(ds, 0, "lzf", payload_file)
        column.n_rows = n_rows
        offsets = column.write(
            np.memmap(block / "node_x.chunks", dtype=np.uint8, mode="r"), sizes, masks, defer=True
        )
        f.create_dataset("table", data=table, chunks=(1024,))
    payload_file.close()
    assert offsets is not None

    place_block(path, block, {"node_x": (offsets, sizes)})

    with h5py.File(path, "r") as f:
        np.testing.assert_array_equal(f["node_x"][...].view(np.uint32), data.view(np.uint32))
        np.testing.assert_array_equal(f["table"][...], table)
    assert not block.exists()


@pytest.mark.parametrize(("name", "axis"), [("node_x", 0), ("edge_index", 1)])
def test_encode_block_keeps_the_rows_of_full_chunks_in_order(tmp_path, name, axis):
    def rows(a, lo, hi):
        return a[lo:hi] if axis == 0 else a[:, lo:hi]

    n_full = 2 * BULK_CHUNK_ROWS
    data = np.arange(2 * (n_full + 100), dtype=np.float32).reshape(-1, 2)
    if axis == 1:
        data = np.ascontiguousarray(data.T)
    block = tmp_path / "block"
    block.mkdir()
    carries = {
        other: np.empty((0, 2) if other_axis == 0 else (2, 0), dtype=np.float32)
        for other, other_axis in BULK_DATASETS.items()
    }
    carries[name] = rows(data, 0, 50)
    np.save(block / f"{name}.npy", rows(data, 50, n_full + 100))

    sizes, masks = encode_block(block, carries, "lzf")[name]

    path = tmp_path / "out.h5"
    with h5py.File(path, "w") as f:
        ds = f.create_dataset(
            name,
            shape=rows(data, 0, 0).shape,
            maxshape=(None, 2) if axis == 0 else (2, None),
            dtype=np.float32,
            chunks=(BULK_CHUNK_ROWS, 2) if axis == 0 else (2, BULK_CHUNK_ROWS),
            compression="lzf",
            shuffle=True,
        )
        column = BulkColumn(ds, axis, "lzf")
        column.n_rows = n_full
        column.write((block / f"{name}.chunks").read_bytes(), sizes, masks)
    with h5py.File(path, "r") as f:
        stored = f[name][:]

    assert sizes.size == 2
    np.testing.assert_array_equal(stored, rows(data, 0, n_full))
