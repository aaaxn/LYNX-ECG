from __future__ import annotations

import os
from pathlib import Path

import pytest

# torch_geometric 2.7 runs a CUDA probe at import time when pytest is loaded
# and a GPU is visible. Child processes inherit both variables.
if "GPU_INDEX" not in os.environ:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

os.environ.setdefault("OMP_NUM_THREADS", "1")


@pytest.fixture
def ecg_datasets_root() -> Path:
    root = os.environ.get("ECG_DATASETS_ROOT")
    if not root:
        pytest.fail("ECG_DATASETS_ROOT is not set. A smoke test verifies nothing without the data.")
    path = Path(root)
    if not path.exists():
        pytest.fail(f"ECG_DATASETS_ROOT does not exist: {path}")
    return path
