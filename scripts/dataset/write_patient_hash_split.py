"""Write the patient-hash train/val split of a graph HDF5 as a split file.

This is the split that LYNX-ECG computed at load time before split files
existed: a patient goes to val when
``sha256(f"{patient_id}:{seed}") % 10000 < val_fraction * 10000``. The paper's
CODE100 runs used ``--val-fraction 0.02 --seed 42``. The output is the CSV of
``split_paper``: put it in ``split_paths.split_paper`` of a train config.

Usage:
    uv run python scripts/dataset/write_patient_hash_split.py \\
        --dataset graph_datasets/code100/<file>.h5 \\
        --val-fraction 0.02 --seed 42 --output splits/code100.csv
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import h5py
import numpy as np

from training.splits import write_split_file


def patient_hash_val_mask(patient_ids: np.ndarray, val_fraction: float, seed: int) -> np.ndarray:
    threshold = int(val_fraction * 10000)
    val_patients = {
        pid
        for pid in np.unique(patient_ids)
        if int(hashlib.sha256(f"{pid}:{seed}".encode()).hexdigest(), 16) % 10000 < threshold
    }
    return np.isin(patient_ids, list(val_patients))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--dataset", required=True, type=Path, help="Graph HDF5 with exam_patient_id."
    )
    parser.add_argument("--val-fraction", required=True, type=float)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if not 0.0 < args.val_fraction < 1.0:
        raise ValueError(f"--val-fraction must be in (0, 1), got {args.val_fraction}")
    if args.output.exists():
        raise FileExistsError(args.output)

    with h5py.File(args.dataset, "r") as h5:
        exam_ids = np.asarray(h5["exam_id"].asstr()[:], dtype=str)
        patient_ids = np.asarray(h5["exam_patient_id"].asstr()[:], dtype=str)
    val = patient_hash_val_mask(patient_ids, args.val_fraction, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_split_file(args.output, train_ids=exam_ids[~val], val_ids=exam_ids[val])
    print(f"{args.output}: train={int((~val).sum())} val={int(val.sum())} exams")


if __name__ == "__main__":
    main()
