from __future__ import annotations

import subprocess
from pathlib import PurePosixPath

import pytest

pytestmark = pytest.mark.unit

ALLOWED_DATA_FILES = {"splits/code_v2/splits.csv.gz"}
GENERATED_DIRS = {"results", "reports", "graph_datasets", "datasets", "figures", "samples"}
DATA_SUFFIXES = {
    ".h5",
    ".hdf5",
    ".pt",
    ".pth",
    ".ckpt",
    ".safetensors",
    ".npy",
    ".npz",
    ".pkl",
    ".pickle",
    ".parquet",
    ".feather",
    ".csv",
    ".tsv",
    ".gz",
    ".zip",
    ".dat",
    ".hea",
    ".mat",
    ".edf",
    ".pdf",
}


def _commit_candidates() -> list[str]:
    out = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
        check=True,
        capture_output=True,
        text=True,
    )
    return out.stdout.splitlines()


def _is_data(path: str) -> bool:
    p = PurePosixPath(path)
    if path in ALLOWED_DATA_FILES:
        return False
    if p.parts[0] in GENERATED_DIRS or (p.parts[0] == "splits" and p.parts[1] != "code_v2"):
        return True
    if p.suffix == ".png":
        return p.parts[0] != "assets"
    return p.suffix in DATA_SUFFIXES


def test_no_data_split_graph_or_result_file_can_be_committed():
    found = [path for path in _commit_candidates() if _is_data(path)]

    assert not found, (
        "These files hold data, split lists, graphs, checkpoints or results, and git would "
        f"commit them: {found}. Untrack each one with 'git rm --cached PATH' and keep it under "
        "ECG_DATASETS_ROOT or results/, which .gitignore covers."
    )
