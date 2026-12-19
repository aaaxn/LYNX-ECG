"""Pack the public CODE-Test release into the HDF5 the dataset loaders read."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from dataset.labels import validate_label_matrix
from dataset.limb_leads import require_limb_lead_identities
from ecg_artifact_io import staged_artifact

RELEASE_LEAD_NAMES = ["DI", "DII", "DIII", "AVL", "AVF", "AVR", "V1", "V2", "V3", "V4", "V5", "V6"]
LEAD_NAMES = ["DI", "DII", "DIII", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"]
LABEL_NAMES = ["1dAVb", "RBBB", "LBBB", "SB", "ST", "AF"]
SAMPLING_RATE_HZ = 400


def pack(release_dir: Path, output: Path) -> None:
    with h5py.File(release_dir / "ecg_tracings.hdf5", "r") as source:
        tracings = source["tracings"][()].astype(np.float32)
    tracings = tracings[:, :, [RELEASE_LEAD_NAMES.index(name) for name in LEAD_NAMES]]
    require_limb_lead_identities(tracings.transpose(0, 2, 1), context=str(release_dir))
    gold = pd.read_csv(release_dir / "annotations" / "gold_standard.csv")
    attributes = pd.read_csv(release_dir / "attributes.csv")
    if not len(tracings) == len(gold) == len(attributes):
        raise ValueError(
            f"row counts differ: tracings {len(tracings)}, labels {len(gold)}, "
            f"attributes {len(attributes)}"
        )
    labels = validate_label_matrix(
        gold[LABEL_NAMES].to_numpy(),
        num_exams=len(gold),
        num_classes=len(LABEL_NAMES),
        context=f"{release_dir}/annotations/gold_standard.csv",
    )
    umask = os.umask(0)
    os.umask(umask)
    with staged_artifact(output) as staged, h5py.File(staged, "w") as h5:
        staged.chmod(0o666 & ~umask)
        h5.create_dataset("tracings", data=tracings)
        h5.create_dataset("exam_id", data=np.arange(len(tracings), dtype=np.int64))
        h5.create_dataset("labels", data=labels)
        h5.create_dataset("age", data=attributes["age"].to_numpy(dtype=np.int32))
        h5.create_dataset("is_male", data=(attributes["sex"] == "M").to_numpy(dtype=np.int8))
        h5.attrs["label_names"] = np.array(LABEL_NAMES, dtype=object)
        h5.attrs["lead_names"] = np.array(LEAD_NAMES, dtype=object)
        h5.attrs["num_exams"] = np.int64(len(tracings))
        h5.attrs["sampling_rate"] = np.int64(SAMPLING_RATE_HZ)
        h5.attrs["source_dataset"] = "codetest"
        h5.attrs["exam_id_semantics"] = "local_synthetic_row_index"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--release-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pack(args.release_dir, args.output)


if __name__ == "__main__":
    main()
