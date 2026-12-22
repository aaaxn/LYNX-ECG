"""CODE-100 (full CODE) WFDB and packed-record loader."""

from __future__ import annotations

import logging
import os
import re
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from itertools import repeat
from pathlib import Path

import numpy as np

from lynx_ecg.data.labels import validate_labels
from lynx_ecg.data.sources import CODE_6CLASS_LABEL_NAMES, ExamSample

logger = logging.getLogger(__name__)

CODE100_LABEL_TAXONOMY = "code100_6class"
CODE100_STORED_LEADS = ("DI", "DII", "V1", "V2", "V3", "V4", "V5", "V6")
TWELVE_LEAD_ORDER = ("DI", "DII", "DIII", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6")
PACK_INDEX = "index.npz"

_SHARD_SPAN, _SCAN_SLICE, _PACK_READ_THREADS = 10_000, 4096, 8
_GAIN_FIELD = re.compile(r"([-+0-9.eE]+)(?:\((-?\d+)\))?(?:/\S+)?")
_FORMATS = {"16": ("<i2", -32768), "32": ("<i4", -2147483648)}
_PACK_SCALARS = ("exam_id", "offset", "nbytes", "fs", "fmt", "sig_len")
_PACK_FIELDS = (*_PACK_SCALARS, "part", "names", "gain", "baseline")


def shard_dir_name(exam_id: int) -> str:
    return f"S{(exam_id // _SHARD_SPAN) * _SHARD_SPAN:07d}"


def _record_path(root_dir: Path, exam_id: int) -> Path:
    return Path(root_dir) / shard_dir_name(exam_id) / f"TNMG{exam_id}_N1"


def _missing_leads_error(lead_names: Sequence[str]) -> str | None:
    upper = [str(n).upper() for n in lead_names]
    missing = [lead for lead in CODE100_STORED_LEADS if lead not in upper]
    return f"missing stored leads {missing} in {upper}" if missing else None


def derive_twelve_lead(signal: np.ndarray, lead_names: Sequence[str]) -> np.ndarray:
    """Reconstruct the standard 12-lead signal from the 8 stored CODE leads."""
    if (err := _missing_leads_error(lead_names)) is not None:
        raise ValueError(f"cannot derive 12-lead signal: {err}")
    sig = np.asarray(signal, dtype=np.float32)
    pos = {str(name).upper(): i for i, name in enumerate(lead_names)}
    di, dii = sig[pos["DI"]], sig[pos["DII"]]
    derived = {"DIII": dii - di, "AVR": -(di + dii) / 2, "AVL": di - dii / 2, "AVF": dii - di / 2}
    rows = [derived[k] if k in derived else sig[pos[k]] for k in TWELVE_LEAD_ORDER]
    return np.stack(rows).astype(np.float32, copy=False)


@dataclass(frozen=True)
class WfdbHeader:
    fs: float
    fmt: str
    sig_len: int
    sig_name: tuple[str, ...]
    adc_gain: tuple[float, ...]
    baseline: tuple[int, ...]


def parse_wfdb_header(text: str, record_path: Path) -> WfdbHeader:
    lines = [line for line in text.splitlines() if line.strip() and not line.startswith("#")]
    rec = lines[0].split()
    if len(rec) < 4 or "/" in rec[1] or "/" in rec[2]:
        raise ValueError(f"{record_path}: unsupported WFDB record line {lines[0]!r}")
    n_sig, fs, sig_len = int(rec[1]), float(rec[2]), int(rec[3])
    dat_name = f"{record_path.name}.dat"
    names, gains, baselines, fmts = [], [], [], set()
    for line in lines[1 : 1 + n_sig]:
        f = line.split()
        m = _GAIN_FIELD.fullmatch(f[2]) if len(f) >= 9 else None
        if f[0] != dat_name or f[1] not in _FORMATS or m is None or not float(m.group(1)) > 0:
            raise ValueError(f"{record_path}: unsupported WFDB signal line {line!r}")
        fmts.add(f[1])
        gains.append(float(m.group(1)))
        baselines.append(int(m.group(2)) if m.group(2) is not None else int(f[4]))
        names.append(" ".join(f[8:]))
    if len(names) != n_sig or len(fmts) != 1:
        raise ValueError(f"{record_path}: unsupported WFDB signal list")
    return WfdbHeader(fs, fmts.pop(), sig_len, tuple(names), tuple(gains), tuple(baselines))


def decode_wfdb_signal(digital: np.ndarray, header: WfdbHeader, record_path: Path) -> np.ndarray:
    """Decode digital WFDB samples to ``[n_sig, sig_len]`` float32, bitwise equal to ``wfdb``."""
    n_sig = len(header.sig_name)
    if digital.size != header.sig_len * n_sig:
        raise ValueError(f"{record_path}: .dat holds {digital.size} != {header.sig_len} x {n_sig}")
    digital = digital.reshape(header.sig_len, n_sig)
    physical = digital.astype(np.float64)
    np.subtract(physical, np.array(header.baseline, dtype=np.int64), physical)
    np.divide(physical, np.array(header.adc_gain, dtype=np.float64), physical)
    physical[digital == _FORMATS[header.fmt][1]] = np.nan
    return np.asarray(physical, dtype=np.float32).T


def _read_wfdb_raw(record_path: Path) -> tuple[WfdbHeader, np.ndarray]:
    h = parse_wfdb_header(record_path.with_suffix(".hea").read_text(), record_path)
    return h, np.fromfile(record_path.with_suffix(".dat"), dtype=_FORMATS[h.fmt][0])


def read_wfdb_record(record_path: Path) -> tuple[WfdbHeader, np.ndarray]:
    """Read header and decoded ``[n_sig, sig_len]`` float32 signal from one WFDB record path."""
    h, dig = _read_wfdb_raw(record_path)
    return h, decode_wfdb_signal(dig, h, record_path)


def read_twelve_lead(root_dir: Path, exam_id: int) -> tuple[np.ndarray, int]:
    """Read one CODE-100 WFDB exam as ``(signal [12, T] float32, sampling_rate_hz)``."""
    h, stored = read_wfdb_record(_record_path(root_dir, exam_id))
    return derive_twelve_lead(stored, h.sig_name), round(h.fs)


@dataclass(frozen=True)
class WfdbRecordStore:
    root_dir: Path

    def header(self, exam_id: int) -> WfdbHeader | None:
        rp = _record_path(self.root_dir, exam_id)
        try:
            return parse_wfdb_header(rp.with_suffix(".hea").read_text(), rp)
        except FileNotFoundError:
            return None

    def read_digital(self, exam_ids: Sequence[int]) -> list[tuple[WfdbHeader, np.ndarray]]:
        return [_read_wfdb_raw(_record_path(self.root_dir, eid)) for eid in exam_ids]

    def subset(self, rows: np.ndarray) -> WfdbRecordStore:
        return self


@dataclass(frozen=True)
class PackedRecords:
    directory: Path
    lead_names: tuple[tuple[str, ...], ...]
    data: dict[str, np.ndarray]
    root_dir: Path | None = None
    _row_of: dict[int, int] | None = None

    @classmethod
    def open(cls, directory: Path, *, root_dir: Path | None = None) -> PackedRecords:
        with np.load(Path(directory) / PACK_INDEX) as idx:
            data = {k: idx[k] for k in _PACK_FIELDS}
            lead_names = tuple(tuple(str(line).split("\t")) for line in idx["lead_names"])
        row_of = {int(eid): i for i, eid in enumerate(data["exam_id"].tolist())}
        return cls(Path(directory), lead_names, data, root_dir, row_of)

    def subset(self, rows: np.ndarray) -> PackedRecords:
        return replace(self, data={k: v[rows] for k, v in self.data.items()}, _row_of=None)

    def _row_header(self, row: int) -> WfdbHeader:
        d = self.data
        names = self.lead_names[int(d["names"][row])]
        n = len(names)
        gains = tuple(float(g) for g in d["gain"][row, :n])
        bases = tuple(int(b) for b in d["baseline"][row, :n])
        fs, fmt, slen = float(d["fs"][row]), str(int(d["fmt"][row])), int(d["sig_len"][row])
        return WfdbHeader(fs, fmt, slen, names, gains, bases)

    def header(self, exam_id: int) -> WfdbHeader | None:
        if self._row_of is not None and (row := self._row_of.get(exam_id)) is not None:
            return self._row_header(row)
        if self.root_dir and _record_path(self.root_dir, exam_id).with_suffix(".hea").exists():
            raise ValueError(
                f"{self.directory}: exam {exam_id} has a WFDB record missing from pack"
            )
        return None

    def read_digital(self, exam_ids: Sequence[int]) -> list[tuple[WfdbHeader, np.ndarray]]:
        d, spans = self.data, {}
        for part in np.unique(d["part"]):
            rows = np.flatnonzero(d["part"] == part)
            lo = int(d["offset"][rows].min())
            hi = int((d["offset"][rows] + d["nbytes"][rows]).max())
            with open(self.directory / "parts" / f"{int(part):05d}.bin", "rb") as fh:
                blob = os.pread(fh.fileno(), hi - lo, lo)
            if len(blob) != hi - lo:
                raise ValueError(f"{self.directory}: part {int(part)} ends before byte {hi}")
            spans[int(part)] = (lo, blob)
        out = []
        for row in range(len(exam_ids)):
            h = self._row_header(row)
            lo, blob = spans[int(d["part"][row])]
            dt = np.dtype(_FORMATS[h.fmt][0])
            cnt, off = int(d["nbytes"][row]) // dt.itemsize, int(d["offset"][row]) - lo
            out.append((h, np.frombuffer(blob, dt, cnt, off)))
        return out


def pack_records(root_dir: Path, exam_ids: Sequence[int], part_path: Path) -> dict[str, np.ndarray]:
    """Copy the ``_N1`` records of ``exam_ids`` into ``part_path``."""
    store = WfdbRecordStore(root_dir)

    def read(eid: int) -> tuple[int, WfdbHeader, bytes] | None:
        if (h := store.header(eid)) is None:
            return None
        return eid, h, _record_path(root_dir, eid).with_suffix(".dat").read_bytes()

    with ThreadPoolExecutor(_PACK_READ_THREADS) as threads:
        recs = [r for r in threads.map(read, exam_ids) if r is not None]
    n, width = len(recs), max((len(h.sig_name) for _, h, _ in recs), default=0)
    gain, baseline = np.zeros((n, width), np.float64), np.zeros((n, width), np.int64)
    offset, nbytes, pos = np.zeros(n, np.int64), np.zeros(n, np.int64), 0
    with open(part_path, "wb") as out:
        for row, (_, h, blob) in enumerate(recs):
            out.write(blob)
            offset[row], nbytes[row], pos = pos, len(blob), pos + len(blob)
            gain[row, : len(h.adc_gain)] = h.adc_gain
            baseline[row, : len(h.baseline)] = h.baseline
    hs = [h for _, h, _ in recs]
    return {
        "exam_id": np.array([e for e, _, _ in recs], np.int64),
        "offset": offset,
        "nbytes": nbytes,
        "fs": np.array([h.fs for h in hs], np.float64),
        "fmt": np.array([int(h.fmt) for h in hs], np.uint8),
        "sig_len": np.array([h.sig_len for h in hs], np.int64),
        "names": np.array(["\t".join(h.sig_name) for h in hs], object),
        "gain": gain,
        "baseline": baseline,
    }


def write_pack(
    root_dir: Path, exam_ids: Sequence[int], directory: Path, map_fn: Callable = map
) -> PackedRecords:
    """Pack the ``_N1`` records of ``exam_ids`` into ``directory``."""
    directory, exam_ids = Path(directory), [int(e) for e in exam_ids]
    if not exam_ids:
        raise ValueError("write_pack requires at least one exam_id")
    (directory / "parts").mkdir(parents=True)
    slices = [exam_ids[i : i + _SCAN_SLICE] for i in range(0, len(exam_ids), _SCAN_SLICE)]
    part_paths = [directory / "parts" / f"{k:05d}.bin" for k in range(len(slices))]
    parts = list(map_fn(pack_records, repeat(Path(root_dir)), slices, part_paths))
    width = max((p["gain"].shape[1] for p in parts), default=0)
    raw_names = np.concatenate([p["names"] for p in parts]).astype(str)
    lead_names, names = np.unique(raw_names, return_inverse=True)
    padded = {
        k: np.concatenate([np.pad(p[k], ((0, 0), (0, width - p[k].shape[1]))) for p in parts])
        for k in ("gain", "baseline")
    }
    part_ids = np.repeat(np.arange(len(parts), dtype=np.int32), [len(p["exam_id"]) for p in parts])
    scalars = {k: np.concatenate([p[k] for p in parts]) for k in _PACK_SCALARS}
    np.savez(
        directory / PACK_INDEX,
        **scalars,
        part=part_ids,
        names=names.astype(np.int32),
        lead_names=lead_names,
        **padded,
    )
    return PackedRecords.open(directory)


@dataclass(frozen=True)
class Code100Block:
    root_dir: Path
    exam_ids: tuple[int, ...]
    patient_ids: tuple[str, ...]
    labels: np.ndarray
    store: WfdbRecordStore | PackedRecords

    def __len__(self) -> int:
        return len(self.exam_ids)

    def take(self, indices: Sequence[int]) -> Code100Block:
        rows = np.asarray(indices, dtype=np.int64)
        eids = tuple(self.exam_ids[i] for i in indices)
        pids = tuple(self.patient_ids[i] for i in indices)
        return Code100Block(self.root_dir, eids, pids, self.labels[rows], self.store.subset(rows))

    def load(self) -> list[ExamSample]:
        recs = self.store.read_digital(self.exam_ids)
        lmeta = (CODE_6CLASS_LABEL_NAMES, CODE100_LABEL_TAXONOMY)
        out = []
        for eid, pid, lab, (h, dig) in zip(
            self.exam_ids, self.patient_ids, self.labels, recs, strict=True
        ):
            raw = decode_wfdb_signal(dig, h, _record_path(self.root_dir, eid))
            sig = derive_twelve_lead(raw, h.sig_name)
            out.append(ExamSample(str(eid), pid, -1, lab.copy(), *lmeta, sig, round(h.fs)))
        return out


def scan_records(
    store: WfdbRecordStore | PackedRecords, exam_ids: Sequence[int], sampling_rate: int | None
) -> tuple[list[bool], dict[int, str]]:
    """Return ``(kept_mask, bad_lead_errors)`` for ``exam_ids`` in ``store``."""
    kept: list[bool] = []
    errors: dict[int, str] = {}
    for eid in exam_ids:
        h = store.header(eid)
        if h is None or (sampling_rate is not None and round(h.fs) != sampling_rate):
            kept.append(False)
        elif (err := _missing_leads_error(h.sig_name)) is not None:
            errors[eid] = err
            kept.append(False)
        else:
            kept.append(True)
    return kept, errors


@dataclass
class Code100Loader:
    """Lazy scanner over CODE-100 WFDB or packed records."""

    root_dir: Path
    sampling_rate: int | None
    limit_exams: int | None = None
    packed_dir: Path | None = None

    def scan(self, map_fn: Callable = map) -> Code100Block:
        import pandas as pd

        root = Path(self.root_dir)
        ann = root / "annotations.csv"
        df = pd.read_csv(ann, usecols=["id_exam", "id_patient", *CODE_6CLASS_LABEL_NAMES])
        if self.limit_exams is not None:
            df = df.head(int(self.limit_exams)).reset_index(drop=True)
        exam_ids = [int(e) for e in df["id_exam"].to_numpy()]
        patient_ids = df["id_patient"].to_numpy()
        labels_all = validate_labels(
            df[list(CODE_6CLASS_LABEL_NAMES)].to_numpy(),
            shape=(len(df), len(CODE_6CLASS_LABEL_NAMES)),
            context=f"CODE-100 annotations {ann}",
        )
        if self.packed_dir is None:
            store: WfdbRecordStore | PackedRecords = WfdbRecordStore(root)
            slices = [exam_ids[i : i + _SCAN_SLICE] for i in range(0, len(exam_ids), _SCAN_SLICE)]
            scans = map_fn(scan_records, repeat(store), slices, repeat(self.sampling_rate))
        else:
            store = PackedRecords.open(Path(self.packed_dir), root_dir=root)
            scans = [scan_records(store, exam_ids, self.sampling_rate)]

        kept_mask: list[bool] = []
        for mask, errs in scans:
            kept_mask.extend(mask)
            for eid, msg in errs.items():
                logger.warning("CODE-100: skipping exam %d: %s", eid, msg)
        keep = np.flatnonzero(kept_mask)
        if keep.size < len(df):
            logger.warning("CODE-100: skipped %d/%d exams", len(df) - keep.size, len(df))
        kept_ids = tuple(exam_ids[i] for i in keep)
        if isinstance(store, PackedRecords) and store._row_of is not None:
            store = store.subset(np.array([store._row_of[eid] for eid in kept_ids], np.int64))
        pids = tuple(str(int(patient_ids[i])) for i in keep)
        return Code100Block(root, kept_ids, pids, labels_all[keep], store)
