"""Write the patient-hash train/val split of a graph HDF5 as a split file."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import h5py
import numpy as np

from training.splits import canonical_patient_ids, write_split_file


def patient_hash_val_mask(patient_ids: np.ndarray, val_fraction: float, seed: int) -> np.ndarray:
    arr = np.asarray(patient_ids)
    threshold = int(val_fraction * 10000)
    val_patients = {
        pid
        for pid in set(arr.flat)
        if int(hashlib.sha256(f"{pid}:{seed}".encode()).hexdigest(), 16) % 10000 < threshold
    }
    return np.fromiter(
        (pid in val_patients for pid in arr.flat), dtype=bool, count=arr.size
    ).reshape(arr.shape)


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
        patient_ids = canonical_patient_ids(np.asarray(h5["exam_patient_id"][:]))
    val = patient_hash_val_mask(patient_ids, args.val_fraction, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_split_file(args.output, train_ids=exam_ids[~val], val_ids=exam_ids[val])
    print(f"{args.output}: train={int((~val).sum())} val={int(val.sum())} exams")


if __name__ == "__main__":
    main()
