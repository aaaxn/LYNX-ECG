from __future__ import annotations

import json
import zlib
from dataclasses import replace

import h5py
import numpy as np
import pytest

from config.models import DatasetConfig
from dataset.hdf5_writer import DatasetWriter
from dataset.labels import LabelContractError
from dataset.records import ExamMetadata, GraphRecord, pack_graphs

pytestmark = pytest.mark.integration


def _config(
    graph_leads=(0, 1),
    method="pip_anchored",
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
    writer = DatasetWriter(
        out,
        config=cfg,
        label_taxonomy="ptbxl_superclass_v1.0.3",
        label_names=("NORM", "MI", "STTC", "CD", "HYP"),
        created_by_version="0.0.1",
    )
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
        writer.add_exam(_fake_metadata(exam_id), graphs)
    writer.finalize()

    with h5py.File(out, "r") as f:
        assert int(f["exam_id"].shape[0]) == 3
        # Each exam owns its 2 leads x 3 beats in write order; every graph has 30 nodes.
        np.testing.assert_array_equal(f["graph_exam_index"][:], np.repeat([0, 1, 2], 6))
        np.testing.assert_array_equal(f["graph_lead"][:], np.tile([0, 0, 0, 1, 1, 1], 3))
        np.testing.assert_array_equal(np.diff(f["graph_node_ptr"][:]), np.full(18, 30))
        assert int(f["graph_node_ptr"][-1]) == int(f["node_x"].shape[0])
        assert int(f["graph_edge_ptr"][-1]) == int(f["edge_index"].shape[1])


def test_writer_add_exam_batch_matches_repeated_add_exam(tmp_path):
    cfg = _config(graph_leads=(0, 1))
    separate = tmp_path / "separate.h5"
    batched = tmp_path / "batched.h5"
    exam_graphs = []
    for exam_id in ("100", "200", "300"):
        graphs = [
            _make_graph(
                exam_id=exam_id,
                lead=lead,
                beat_index=lead,
                start=100 * lead,
                end=100 * lead + 200,
                rpeak=100 * lead + 80,
                n_nodes=12,
            )
            for lead in (0, 1)
        ]
        exam_graphs.append((_fake_metadata(exam_id), graphs))

    w = DatasetWriter(
        separate,
        config=cfg,
        label_taxonomy="ptbxl_superclass_v1.0.3",
        label_names=("NORM", "MI", "STTC", "CD", "HYP"),
        created_by_version="0.0.1",
    )
    for metadata, graphs in exam_graphs:
        w.add_exam(metadata, graphs)
    w.finalize()

    w = DatasetWriter(
        batched,
        config=cfg,
        label_taxonomy="ptbxl_superclass_v1.0.3",
        label_names=("NORM", "MI", "STTC", "CD", "HYP"),
        created_by_version="0.0.1",
    )
    w.add_exam_batch(exam_graphs)
    w.finalize()

    with h5py.File(separate, "r") as f_sep, h5py.File(batched, "r") as f_batch:
        for key in f_sep:
            if f_sep[key].dtype.kind in {"O", "S", "U"}:
                assert f_sep[key].asstr()[:].tolist() == f_batch[key].asstr()[:].tolist()
            else:
                np.testing.assert_array_equal(np.asarray(f_sep[key]), np.asarray(f_batch[key]))


def test_writer_attrs_contain_required_fields(tmp_path):
    cfg = _config()
    out = tmp_path / "attrs.h5"
    writer = DatasetWriter(
        out,
        config=cfg,
        label_taxonomy="ptbxl_superclass_v1.0.3",
        label_names=("NORM", "MI", "STTC", "CD", "HYP"),
        created_by_version="0.0.1",
    )
    writer.add_exam(
        _fake_metadata("1"),
        [_make_graph(exam_id="1", lead=0, beat_index=0, start=0, end=499, rpeak=250, n_nodes=20)],
    )
    writer.finalize()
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


def test_writer_overwrite_protection(tmp_path):
    cfg = _config()
    out = tmp_path / "exists.h5"
    out.touch()
    with pytest.raises(FileExistsError):
        DatasetWriter(
            out,
            config=cfg,
            label_taxonomy="ptbxl_superclass_v1.0.3",
            label_names=("NORM", "MI", "STTC", "CD", "HYP"),
            created_by_version="0.0.1",
        )
    w = DatasetWriter(
        out,
        config=cfg,
        label_taxonomy="ptbxl_superclass_v1.0.3",
        label_names=("NORM", "MI", "STTC", "CD", "HYP"),
        created_by_version="0.0.1",
        overwrite=True,
    )
    w.add_exam(
        _fake_metadata("1"),
        [_make_graph(exam_id="1", lead=0, beat_index=0, start=0, end=499, rpeak=250, n_nodes=20)],
    )
    w.finalize()


def test_writer_zero_graphs_raises_atomically(tmp_path):
    cfg = _config()
    path = tmp_path / "zero.h5"
    w = DatasetWriter(
        path,
        config=cfg,
        label_taxonomy="ptbxl_superclass_v1.0.3",
        label_names=("NORM", "MI", "STTC", "CD", "HYP"),
        created_by_version="0.0.1",
    )
    with pytest.raises(ValueError, match="zero graphs"):
        w.add_exam(_fake_metadata("1"), [])
    w.finalize()

    with h5py.File(path, "r") as f:
        assert f["exam_id"].shape == (0,)
        assert f["graph_exam_index"].shape == (0,)


def test_writer_duplicate_exam_id_raises(tmp_path):
    cfg = _config()
    w = DatasetWriter(
        tmp_path / "dup.h5",
        config=cfg,
        label_taxonomy="ptbxl_superclass_v1.0.3",
        label_names=("NORM", "MI", "STTC", "CD", "HYP"),
        created_by_version="0.0.1",
    )
    g = _make_graph(exam_id="1", lead=0, beat_index=0, start=0, end=499, rpeak=250, n_nodes=20)
    w.add_exam(_fake_metadata("1"), [g])
    with pytest.raises(ValueError, match="Duplicate exam_id"):
        w.add_exam(_fake_metadata("1"), [g])
    w.finalize()


@pytest.mark.parametrize(
    ("metadata", "message"),
    [
        (
            lambda: replace(
                _fake_metadata("bad-names"),
                label_names=("MI", "NORM", "STTC", "CD", "HYP"),
            ),
            "expected order",
        ),
        (
            lambda: replace(_fake_metadata("bad-taxonomy"), label_taxonomy="other"),
            "taxonomy",
        ),
        (
            lambda: replace(_fake_metadata("bad-shape"), labels=np.zeros((1, 5), dtype=np.uint8)),
            "shape",
        ),
        (
            lambda: replace(
                _fake_metadata("bad-values"),
                labels=np.array([0, 2, 0, 0, 0], dtype=np.int64),
            ),
            "binary",
        ),
    ],
)
def test_writer_rejects_invalid_exam_label_metadata(tmp_path, metadata, message):
    path = tmp_path / f"{message}.h5"
    w = DatasetWriter(
        path,
        config=_config(),
        label_taxonomy="ptbxl_superclass_v1.0.3",
        label_names=("NORM", "MI", "STTC", "CD", "HYP"),
        created_by_version="test",
    )
    graph = _make_graph(
        exam_id=metadata().exam_id,
        lead=0,
        beat_index=0,
        start=0,
        end=499,
        rpeak=250,
        n_nodes=20,
    )

    with pytest.raises(LabelContractError, match=message):
        w.add_exam(metadata(), [graph])
    w.finalize()


def test_writer_preflights_whole_batch_before_any_append(tmp_path):
    path = tmp_path / "atomic-label-batch.h5"
    label_names = ("NORM", "MI", "STTC", "CD", "HYP")
    w = DatasetWriter(
        path,
        config=_config(),
        label_taxonomy="ptbxl_superclass_v1.0.3",
        label_names=label_names,
        created_by_version="test",
    )
    first = _fake_metadata("first")
    w.add_exam(
        first,
        [
            _make_graph(
                exam_id="first", lead=0, beat_index=0, start=0, end=499, rpeak=250, n_nodes=20
            )
        ],
    )
    before_counts = (w.n_exams, w.n_graphs, w.n_nodes, w.n_edges)
    invalid = replace(
        _fake_metadata("invalid"),
        labels=np.array([0, 2, 0, 0, 0], dtype=np.int64),
    )
    valid_second = _fake_metadata("second")
    second_graph = _make_graph(
        exam_id="second", lead=0, beat_index=0, start=0, end=499, rpeak=250, n_nodes=20
    )
    invalid_graph = _make_graph(
        exam_id="invalid", lead=0, beat_index=0, start=0, end=499, rpeak=250, n_nodes=20
    )

    with pytest.raises(LabelContractError, match=r"invalid.*binary"):
        w.add_packed_exam_batch(
            [
                (valid_second, pack_graphs([second_graph])),
                (invalid, pack_graphs([invalid_graph])),
            ]
        )

    assert (w.n_exams, w.n_graphs, w.n_nodes, w.n_edges) == before_counts
    w.finalize()

    with h5py.File(path, "r") as f:
        assert f["exam_id"].asstr()[:].tolist() == ["first"]
        assert f["graph_exam_index"][:].tolist() == [0]
        assert f["node_x"].shape[0] == 20
        assert f["edge_index"].shape[1] == 20
        assert f["exam_labels"].shape[0] == 1


def test_writer_never_stores_edge_attr(tmp_path):
    """edge_attr is derived at load time, never stored, but the names attr
    still declares what loaders must derive."""
    cfg = _config(edge_attr_names=("delta_t", "delta_y"))
    out = tmp_path / "noattr.h5"
    w = DatasetWriter(
        out,
        config=cfg,
        label_taxonomy="ptbxl_superclass_v1.0.3",
        label_names=("NORM", "MI", "STTC", "CD", "HYP"),
        created_by_version="0.0.1",
    )
    g = _make_graph(exam_id="1", lead=0, beat_index=0, start=0, end=499, rpeak=250, n_nodes=20)
    w.add_exam(_fake_metadata("1"), [g])
    w.finalize()
    with h5py.File(out, "r") as f:
        assert "edge_attr" not in f
        assert [str(n) for n in f.attrs["edge_attr_names"]] == ["delta_t", "delta_y"]


def test_writer_rejects_graph_exceeding_int16_nodes(tmp_path):
    """int16 edge_index requires every graph to have at most 32768 nodes."""
    cfg = _config()
    w = DatasetWriter(
        tmp_path / "too_big.h5",
        config=cfg,
        label_taxonomy="ptbxl_superclass_v1.0.3",
        label_names=("NORM", "MI", "STTC", "CD", "HYP"),
        created_by_version="0.0.1",
    )
    n_nodes = np.iinfo(np.int16).max + 2
    g = _make_graph(
        exam_id="1",
        lead=0,
        beat_index=0,
        start=0,
        end=n_nodes - 1,
        rpeak=n_nodes // 2,
        n_nodes=n_nodes,
    )
    assert g.node_x.shape[0] > np.iinfo(np.int16).max + 1
    with pytest.raises(ValueError, match="int16"):
        w.add_exam(_fake_metadata("1"), [g])
    w.finalize()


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
    w = DatasetWriter(
        out,
        config=cfg,
        label_taxonomy="ptbxl_superclass_v1.0.3",
        label_names=("NORM", "MI", "STTC", "CD", "HYP"),
        created_by_version="0.0.1",
    )
    w.add_exam(_fake_metadata("42"), [g])
    w.finalize()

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


def test_exit_propagates_finalize_error_and_closes_handle(tmp_path):
    out = tmp_path / "boom.h5"
    writer = DatasetWriter(
        out,
        config=_config(),
        label_taxonomy="ptbxl_superclass_v1.0.3",
        label_names=("NORM", "MI", "STTC", "CD", "HYP"),
        created_by_version="test",
    )
    handle = writer._h5
    assert handle

    def _boom(*args, **kwargs):
        raise RuntimeError("disk full")

    writer.finalize = _boom

    with pytest.raises(RuntimeError, match="disk full"), writer:
        pass

    assert not handle


def _write_three_exams(out_path, *, compression: str) -> None:
    config = _config()
    config = config.model_copy(
        update={"build": config.build.model_copy(update={"compression": compression})}
    )
    with DatasetWriter(
        out_path,
        config=config,
        label_taxonomy="ptbxl_superclass_v1.0.3",
        label_names=("NORM", "MI", "STTC", "CD", "HYP"),
        created_by_version="test",
    ) as w:
        for exam_id in ("1", "2", "3"):
            graphs = [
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
            ]
            w.add_exam(_fake_metadata(exam_id), graphs)


def test_writer_lzf_compression_identical_values_smaller_bulk(tmp_path):
    """``build.compression="lzf"`` changes only the storage layout of the bulk
    per-node / per-edge datasets: every dataset's *values* (and the attrs) are
    identical to an uncompressed build, the bulk datasets carry the lzf filter,
    and the small per-exam / per-graph index arrays stay raw."""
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
