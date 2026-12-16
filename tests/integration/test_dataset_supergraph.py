from __future__ import annotations

import h5py
import numpy as np
import pytest
import torch
from torch_geometric.data import Batch

from config.train_models import SubgraphRepresentationConfig
from tests.fixtures.synthetic_graph_hdf5 import build_tiny_hdf5 as _build_tiny_h5
from training.dataset import ExamGraphDataset, GraphIndexArrays, HierData

pytestmark = pytest.mark.integration


def test_dataset_derives_edge_attr_and_shapes(tmp_path):
    h5_path = _build_tiny_h5(tmp_path)
    ds = ExamGraphDataset(h5_path, exam_indices=[0, 1, 2], num_leads=2)
    item = ds[0]
    assert isinstance(item, HierData)
    assert item.edge_attr.shape == (item.edge_index.size(1), 2)
    assert bool((item.edge_index[0] < item.edge_index[1]).all())
    assert bool((item.edge_attr[:, 0] > 0).all())
    assert item.subgraph_lead.tolist() == [0, 0, 0, 1, 1, 1]
    assert item.subgraph_exam.tolist() == [0] * 6
    assert item.node_rpeak_t.shape[0] == item.x.shape[0]
    assert item.beat_feat.shape[0] == 6 and item.beat_rpeak_t.shape[0] == 6
    assert item.y.shape == (5,) and item.y[0].item() == 1.0


def test_dataset_rejects_obsolete_stored_edge_attributes(tmp_path):
    h5_path = _build_tiny_h5(tmp_path)
    with h5py.File(h5_path, "r+") as f:
        f.create_dataset("edge_attr", data=np.empty((0, 2), dtype=np.float32))
    with pytest.raises(ValueError, match="unexpected edge_attr dataset"):
        ExamGraphDataset(h5_path, exam_indices=[0], num_leads=2)


def test_dataset_rejects_nonbinary_stored_labels(tmp_path):
    h5_path = _build_tiny_h5(tmp_path)
    with h5py.File(h5_path, "r+") as f:
        f["exam_labels"][0, 0] = 2
    with pytest.raises(ValueError, match="binary"):
        GraphIndexArrays.from_hdf5(h5_path)


def test_dataset_rejects_num_leads_mismatch(tmp_path):
    h5_path = _build_tiny_h5(tmp_path)
    with pytest.raises(ValueError, match="graph_leads"):
        ExamGraphDataset(h5_path, exam_indices=[0], num_leads=1)


def test_dataset_rejects_later_exam_corrupted_node_time(tmp_path):
    h5_path = _build_tiny_h5(tmp_path)
    with h5py.File(h5_path, "r+") as f:
        n1 = int(f["exam_node_ptr"][1])
        f["node_t_sample"][n1 + 1] = f["node_t_sample"][n1]
    ds = ExamGraphDataset(h5_path, exam_indices=[0, 1], num_leads=2)
    _ = ds[0]
    with pytest.raises(ValueError, match="strictly increasing"):
        ds[1]


def test_dataset_supports_temporal_chain_and_zero_edge_attrs(tmp_path):
    h5_path = _build_tiny_h5(tmp_path)
    rep = SubgraphRepresentationConfig(adjacency="temporal_chain", edge_attributes="zero")
    ds = ExamGraphDataset(h5_path, exam_indices=[0, 1], num_leads=2, subgraph_representation=rep)
    assert not ds.packed
    item = ds[0]
    assert item.edge_index.size(1) == item.x.size(0) - 6
    assert torch.equal(item.edge_attr, torch.zeros_like(item.edge_attr))


def test_pyg_batch_and_shared_index_arrays_parity(tmp_path):
    h5_path = _build_tiny_h5(tmp_path)
    arrays = GraphIndexArrays.from_hdf5(h5_path)
    shared = ExamGraphDataset(h5_path, exam_indices=[0, 1, 2], num_leads=2, arrays=arrays)
    standalone = ExamGraphDataset(h5_path, exam_indices=[0, 1, 2], num_leads=2)

    a, b = shared[1], standalone[1]
    assert torch.equal(a.x, b.x)
    assert torch.equal(a.edge_index, b.edge_index)
    assert torch.equal(a.edge_attr, b.edge_attr)
    assert torch.equal(a.y, b.y)

    batch = Batch.from_data_list([shared[0], shared[1]])
    assert batch.subgraph_exam.tolist() == [0] * 6 + [1] * 6
    assert int(batch.subgraph_node_batch.max()) == 11
    assert int(batch.num_graphs) == 2
