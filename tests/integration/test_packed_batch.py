from __future__ import annotations

import dataclasses

import numpy as np
import pytest
import torch
from torch_geometric.data import Batch

from config.train_models import SubgraphRepresentationConfig
from tests.fixtures.synthetic_graph_hdf5 import build_tiny_hdf5
from training.dataset import ExamGraphDataset
from training.loaders import exam_loader
from training.packed_batch import HierBatch, PackedBatch

pytestmark = pytest.mark.integration


def _assert_equal_to_collation(batch: HierBatch, ds: ExamGraphDataset, items: list[int]) -> None:
    reference = Batch.from_data_list([ds[i] for i in items])
    assert batch.num_graphs == reference.num_graphs
    groups = torch.stack([reference.subgraph_exam, reference.subgraph_lead], dim=1)
    _, beats_per_lead = torch.unique(groups, dim=0, return_counts=True)
    assert batch.max_lead_beats == int(beats_per_lead.max())
    for field in dataclasses.fields(batch):
        if field.name in ("num_graphs", "max_lead_beats"):
            continue
        got = getattr(batch, field.name)
        if got is None:
            assert field.name not in reference, field.name
            continue
        want = getattr(reference, field.name)
        assert got.dtype == want.dtype, field.name
        assert torch.equal(got, want), field.name


@pytest.mark.parametrize("beat_timing", [False, True])
def test_packed_batches_equal_pyg_collation_of_the_items(tmp_path, beat_timing: bool) -> None:
    ds = ExamGraphDataset(
        build_tiny_hdf5(tmp_path), exam_indices=[2, 0, 1], num_leads=2, beat_timing=beat_timing
    )
    assert ds.packed
    for items in ([0, 1, 2], [2, 0], [1], [-1, 0]):
        packed = ds.__getitems__(items)
        assert isinstance(packed, PackedBatch)
        _assert_equal_to_collation(packed.to("cpu"), ds, items)


@pytest.mark.parametrize(
    "beat_timing",
    [
        False,
    ],
)
def test_loader_yields_the_batches_of_the_sampler_order(tmp_path, beat_timing: bool) -> None:
    ds = ExamGraphDataset(
        build_tiny_hdf5(tmp_path), exam_indices=[0, 1, 2], num_leads=2, beat_timing=beat_timing
    )
    order = [2, 0, 1]
    batches = list(exam_loader(ds, batch_size=2, sampler=order, num_workers=0))
    assert [b.to("cpu").num_graphs for b in batches] == [2, 1]
    _assert_equal_to_collation(batches[0].to("cpu"), ds, order[:2])
    _assert_equal_to_collation(batches[1].to("cpu"), ds, order[2:])
    np.testing.assert_array_equal(
        torch.cat([b.y for b in batches]).view(3, -1).numpy(), ds.labels[order]
    )


@pytest.mark.parametrize(
    ("symmetrize_edges", "representation"),
    [
        (True, SubgraphRepresentationConfig()),
        (False, SubgraphRepresentationConfig(adjacency="temporal_chain")),
        (False, SubgraphRepresentationConfig(edge_attributes="zero")),
    ],
)
def test_other_representations_keep_pyg_collation(
    tmp_path, symmetrize_edges: bool, representation: SubgraphRepresentationConfig
) -> None:
    ds = ExamGraphDataset(
        build_tiny_hdf5(tmp_path),
        exam_indices=[0, 1, 2],
        num_leads=2,
        symmetrize_edges=symmetrize_edges,
        subgraph_representation=representation,
    )
    (batch,) = list(exam_loader(ds, batch_size=3, shuffle=False, num_workers=0))
    reference = Batch.from_data_list([ds[i] for i in range(3)])
    assert torch.equal(batch.edge_index, reference.edge_index)
    assert torch.equal(batch.edge_attr, reference.edge_attr)


def test_packed_read_validates_an_exam_on_its_first_visit(tmp_path) -> None:
    import h5py

    h5_path = build_tiny_hdf5(tmp_path)
    with h5py.File(h5_path, "r+") as f:
        start = int(f["graph_edge_ptr"][int(np.flatnonzero(f["graph_exam_index"][:] == 1)[0])])
        f["edge_index"][:, start] = f["edge_index"][:, start][::-1]
    ds = ExamGraphDataset(h5_path, exam_indices=[0, 1, 2], num_leads=2)
    ds.__getitems__([0])
    with pytest.raises(ValueError):
        ds.__getitems__([0, 1])
