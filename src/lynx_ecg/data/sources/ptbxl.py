"""PTB-XL loader."""

from __future__ import annotations

import ast
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from lynx_ecg.data.sources import CODE_6CLASS_LABEL_NAMES, ExamSample

PTBXL_SUPERCLASS_TAXONOMY = "ptbxl_superclass_v1.0.3"
PTBXL_SUPERCLASS_NAMES: tuple[str, ...] = ("NORM", "MI", "STTC", "CD", "HYP")
PTBXL_CODE6_STRICT_TAXONOMY = "code6_ptbxl_strict_scp_v1.0.3"
CODE6_SCP_MAPPING: dict[str, tuple[str, ...]] = {
    "1dAVb": ("1AVB",),
    "RBBB": ("CRBBB",),
    "LBBB": ("CLBBB",),
    "SB": ("SBRAD",),
    "AF": ("AFIB",),
    "ST": ("STACH",),
}


def code6_labels_from_scp(
    scp_codes: dict, mapping: dict[str, tuple[str, ...]] = CODE6_SCP_MAPPING
) -> np.ndarray:
    """Multi-hot CODE-6 label vector for one exam, by SCP-code presence."""
    present = set(scp_codes)
    return np.array(
        [any(c in present for c in mapping[k]) for k in CODE_6CLASS_LABEL_NAMES], np.uint8
    )


@dataclass
class PTBXLLoader:
    """Iterable loader over PTB-XL exams at the requested sampling rate."""

    release_dir: Path
    sampling_rate: int
    limit_exams: int | None = None
    label_mapping: str = "superclass5"

    def __post_init__(self) -> None:
        if self.label_mapping not in ("superclass5", "code6_strict"):
            raise ValueError(f"unsupported label_mapping={self.label_mapping!r}")
        self.release_dir, self.sampling_rate = Path(self.release_dir), int(self.sampling_rate)

    def __iter__(self) -> Iterator[ExamSample]:
        import pandas as pd
        import wfdb

        if self.sampling_rate not in (100, 500):
            raise ValueError(f"PTB-XL only ships 100 Hz and 500 Hz; got {self.sampling_rate}")
        df = pd.read_csv(self.release_dir / "ptbxl_database.csv", index_col="ecg_id")
        if missing := sorted({"patient_id", "strat_fold"} - set(df.columns)):
            raise ValueError(f"PTB-XL metadata missing required columns: {missing}")
        if self.limit_exams is not None:
            df = df.head(int(self.limit_exams))
        for col, lo, hi in (("patient_id", 1, float("inf")), ("strat_fold", 1, 10)):
            raw = df[col]
            is_bool = raw.map(lambda v: isinstance(v, (bool, np.bool_))).to_numpy()
            num = pd.to_numeric(raw, errors="coerce").to_numpy()
            bad = is_bool | ~np.isfinite(num) | (num != np.floor(num)) | (num < lo) | (num > hi)
            if bool(np.any(bad)):
                raise ValueError(f"PTB-XL metadata column {col!r} contains invalid values")

        scps = df.scp_codes.apply(ast.literal_eval)
        if self.label_mapping == "superclass5":
            names, tax = PTBXL_SUPERCLASS_NAMES, PTBXL_SUPERCLASS_TAXONOMY
            agg = pd.read_csv(self.release_dir / "scp_statements.csv", index_col=0)
            cls_of = agg[agg.diagnostic == 1]["diagnostic_class"].to_dict()
            labels_list = [
                np.array([int(any(cls_of.get(k) == n for k in sc)) for n in names], np.uint8)
                for sc in scps
            ]
        else:
            names, tax = CODE_6CLASS_LABEL_NAMES, PTBXL_CODE6_STRICT_TAXONOMY
            labels_list = [code6_labels_from_scp(sc) for sc in scps]

        col = "filename_lr" if self.sampling_rate == 100 else "filename_hr"
        for (ecg_id, row), labels in zip(df.iterrows(), labels_list, strict=True):
            rec = wfdb.rdrecord(str((self.release_dir / row[col]).with_suffix("")))
            sig = np.asarray(rec.p_signal, dtype=np.float32).T
            eid, pid, fold = str(int(ecg_id)), str(int(row["patient_id"])), int(row["strat_fold"])
            yield ExamSample(eid, pid, fold, labels, names, tax, sig, self.sampling_rate)
