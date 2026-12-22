"""Pack the public CODE-Test release into the HDF5 the dataset loaders read."""

from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from lynx_ecg.data.labels import validate_labels
from lynx_ecg.data.limb_leads import check_limb_lead_order
from lynx_ecg.files import staged_artifact

RELEASE_LEAD_NAMES = ["DI", "DII", "DIII", "AVL", "AVF", "AVR", "V1", "V2", "V3", "V4", "V5", "V6"]
LEAD_NAMES = ["DI", "DII", "DIII", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"]
LABEL_NAMES = ["1dAVb", "RBBB", "LBBB", "SB", "ST", "AF"]
SAMPLING_RATE_HZ = 400


def pack(release_dir: Path, output: Path) -> None:
    with h5py.File(release_dir / "ecg_tracings.hdf5", "r") as source:
        tracings = source["tracings"][()].astype(np.float32)
    tracings = tracings[:, :, [RELEASE_LEAD_NAMES.index(name) for name in LEAD_NAMES]]
    check_limb_lead_order(tracings.transpose(0, 2, 1), context=str(release_dir))
    gold = pd.read_csv(release_dir / "annotations" / "gold_standard.csv")
    attrs = pd.read_csv(release_dir / "attributes.csv")
    if not len(tracings) == len(gold) == len(attrs):
        raise ValueError(f"row counts differ: {len(tracings)}, {len(gold)}, {len(attrs)}")
    labels = validate_labels(
        gold[LABEL_NAMES].to_numpy(),
        shape=(len(gold), len(LABEL_NAMES)),
        context=f"{release_dir}/annotations/gold_standard.csv",
    )
    with staged_artifact(output) as staged, h5py.File(staged, "w") as h5:
        h5.create_dataset("tracings", data=tracings)
        h5.create_dataset("exam_id", data=np.arange(len(tracings), dtype=np.int64))
        h5.create_dataset("labels", data=labels)
        h5.create_dataset("age", data=attrs["age"].to_numpy(dtype=np.int32))
        h5.create_dataset("is_male", data=(attrs["sex"] == "M").to_numpy(dtype=np.int8))
        h5.attrs.update(
            {
                "label_names": np.array(LABEL_NAMES, dtype=object),
                "lead_names": np.array(LEAD_NAMES, dtype=object),
                "num_exams": np.int64(len(tracings)),
                "sampling_rate": np.int64(SAMPLING_RATE_HZ),
                "source_dataset": "codetest",
                "exam_id_semantics": "local_synthetic_row_index",
            }
        )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--release-dir", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    pack(args.release_dir, args.output)


if __name__ == "__main__":
    main()
