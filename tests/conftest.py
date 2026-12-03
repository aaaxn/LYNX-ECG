from __future__ import annotations

import os
from pathlib import Path

import pytest

# A test run sees a GPU only when GPU_INDEX is set. torch_geometric 2.7 runs a
# CUDA probe at import time when pytest is loaded and a GPU is visible, so
# without this every run holds a CUDA context. Child processes inherit both
# variables.
if "GPU_INDEX" not in os.environ:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

# The tests use small tensors. torch's default of one thread per core makes
# them wait on thread synchronization, worst on a loaded many-core host.
os.environ.setdefault("OMP_NUM_THREADS", "1")


@pytest.fixture
def ecg_datasets_root() -> Path:
    root = os.environ.get("ECG_DATASETS_ROOT")
    if not root:
        pytest.skip("ECG_DATASETS_ROOT is not set")
    path = Path(root)
    if not path.exists():
        pytest.skip(f"datasets root not found on disk: {path}")
    return path
