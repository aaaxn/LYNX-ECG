from __future__ import annotations

import h5py
import ig_region_lift as lift
import numpy as np
import pytest
import torch

pytestmark = pytest.mark.unit


def test_empirical_feature_median_reads_small_dataset_exactly(tmp_path):
    path = tmp_path / "train.h5"
    node_x = np.array(
        [[-2.0, 0.0], [0.0, 0.25], [2.0, 0.75], [10.0, 1.0]],
        dtype=np.float32,
    )
    with h5py.File(path, "w") as h5:
        h5.create_dataset("node_x", data=node_x)

    median = lift.empirical_feature_median(path, sample_nodes=100, seed=7)

    np.testing.assert_allclose(median, [1.0, 0.5])


def test_make_empirical_baseline_expands_feature_vector():
    inputs_x = torch.ones((3, 2), dtype=torch.float32)

    baseline = lift.make_ig_baseline(
        inputs_x,
        mode="empirical_feature_median",
        empirical_median=np.array([0.25, 0.5], dtype=np.float32),
    )

    assert baseline is not None
    torch.testing.assert_close(
        baseline,
        torch.tensor([[0.25, 0.5], [0.25, 0.5], [0.25, 0.5]]),
    )
