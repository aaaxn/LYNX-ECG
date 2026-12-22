"""CODE-15 / CODE-test HDF5 loader."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np

from lynx_ecg.data.labels import validate_label_definition, validate_labels
from lynx_ecg.data.schema import decode_vlen_str
from lynx_ecg.data.sources import CODE_6CLASS_LABEL_NAMES, ExamSample

CODE15_LABEL_TAXONOMIES = {"code15": "code15_6class", "codetest": "codetest_6class"}
_H5_READ_BATCH = 512


@dataclass
class Code15Loader:
    """Iterable loader over CODE-15 / CODE-test exams in a packed HDF5 file."""

    hdf5_path: Path
    dataset_source: str
    sampling_rate: int
    limit_exams: int | None = None

    def __post_init__(self) -> None:
        if self.dataset_source not in CODE15_LABEL_TAXONOMIES:
            raise ValueError(f"Unsupported dataset_source: {self.dataset_source!r}")
        self.hdf5_path, self.sampling_rate = Path(self.hdf5_path), int(self.sampling_rate)

    def __iter__(self) -> Iterator[ExamSample]:
        tax = CODE15_LABEL_TAXONOMIES[self.dataset_source]
        ctx = f"{self.hdf5_path} 'label_names'"
        with h5py.File(self.hdf5_path, "r") as f:
            if "labels" not in f or "label_names" not in f.attrs:
                raise ValueError(f"{self.hdf5_path}: missing 'labels' or 'label_names'")
            raw, _ = validate_label_definition(
                [decode_vlen_str(v) for v in f.attrs["label_names"]], tax, context=ctx
            )
            if set(raw) != set(CODE_6CLASS_LABEL_NAMES):
                extra = sorted(set(raw) - set(CODE_6CLASS_LABEL_NAMES))
                missing = sorted(set(CODE_6CLASS_LABEL_NAMES) - set(raw))
                raise ValueError(f"{ctx}: missing={missing}, extra={extra}")
            perm = [raw.index(n) for n in CODE_6CLASS_LABEL_NAMES]
            total = int(f["exam_id"].shape[0])
            n = min(total, int(self.limit_exams)) if self.limit_exams is not None else total
            if f["labels"].shape != (total, len(raw)):
                raise ValueError(
                    f"{self.hdf5_path}: labels shape {f['labels'].shape} != {(total, len(raw))}"
                )
            labels_all = validate_labels(
                f["labels"][:n][:, perm],
                shape=(n, len(CODE_6CLASS_LABEL_NAMES)),
                context=f"{self.hdf5_path} 'labels'",
            )
            exam_ids = f["exam_id"][:n]
            patient_ids = f["patient_id"][:n] if "patient_id" in f else None
            signal_ds = f["tracings" if "tracings" in f else "signal"]

            for start in range(0, n, _H5_READ_BATCH):
                stop = min(start + _H5_READ_BATCH, n)
                sigs = np.transpose(np.asarray(signal_ds[start:stop], dtype=np.float32), (0, 2, 1))
                for i in range(stop - start):
                    eid = decode_vlen_str(exam_ids[start + i])
                    pid = (
                        decode_vlen_str(patient_ids[start + i])
                        if patient_ids is not None
                        else "unknown"
                    )
                    lab = labels_all[start + i].copy()
                    yield ExamSample(
                        eid, pid, -1, lab, CODE_6CLASS_LABEL_NAMES, tax, sigs[i], self.sampling_rate
                    )
