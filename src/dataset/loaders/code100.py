"""CODE-100 (full CODE) loader.

Streams the *first* WFDB record (``_N1``) of each annotated exam from the raw
CODE dataset staged as a WFDB tree under ``$ECG_DATASETS_ROOT/code100/``:

- ``annotations.csv``. Per-exam attributes + the six binary labels
  (``1dAVb, RBBB, LBBB, SB, AF, ST``), keyed by ``id_exam`` / ``id_patient``.
- ``S<XXX>0000/TNMG<id_exam>_N<k>.hea`` + ``.dat``. WFDB records. Exam ``E``
  lives in shard ``S<floor(E/10000)*10000>`` (zero-padded to 7 digits). An exam
  may have several successive records (``_Nk``); this loader takes ``_N1`` only,
  matching the CODE-15 / Nature-paper convention.

The raw CODE waveforms store the **8 physically-recorded leads**
(``DI, DII, V1..V6``); this loader reconstructs the standard **12-lead** signal
(``DI, DII, DIII, AVR, AVL, AVF, V1..V6``, identical to code15/codetest) by
deriving the four augmented limb leads as exact linear combinations of DI and
DII (see :func:`derive_twelve_lead`).

CODE-100 is natively mixed-rate: most ``_N1`` records are 300 Hz, about 1.4%
are 600 Hz, and a few are 500 Hz. With ``sampling_rate=None`` (variant
``wfdb``) the loader yields every record at its own header rate, and the
build resamples it to the config's ``resample_to_hz``. With an integer
``sampling_rate`` (variant ``wfdb_300hz``) it keeps only records at that
rate and skips the others. Annotated exams whose ``_N1`` record is missing on
disk are skipped. Both skip counts are logged at end of iteration.

Label taxonomy: ``code100_6class`` (same six classes and order as CODE-15).
"""

from __future__ import annotations

import logging
import os
import re
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from dataset.labels import validate_label_matrix
from dataset.loaders import CODE_6CLASS_LABEL_NAMES, ExamSample

logger = logging.getLogger(__name__)

CODE100_LABEL_TAXONOMY = "code100_6class"

CODE100_STORED_LEADS: tuple[str, ...] = ("DI", "DII", "V1", "V2", "V3", "V4", "V5", "V6")
TWELVE_LEAD_ORDER: tuple[str, ...] = (
    "DI",
    "DII",
    "DIII",
    "AVR",
    "AVL",
    "AVF",
    "V1",
    "V2",
    "V3",
    "V4",
    "V5",
    "V6",
)

_SHARD_SPAN = 10_000


def derive_twelve_lead(signal: np.ndarray, lead_names: Sequence[str]) -> np.ndarray:
    """Reconstruct the standard 12-lead signal from the 8 stored CODE leads.

    A diagnostic 12-lead ECG has only 8 independent signals: ``DI``, ``DII`` and
    ``V1..V6`` (what CODE stores). The four augmented limb leads are exact linear
    combinations of ``DI`` and ``DII``, the same construction code15/codetest use::

        DIII = DII - DI
        AVR  = -(DI + DII) / 2
        AVL  = DI - DII / 2
        AVF  = DII - DI / 2

    ``signal`` is ``[n_stored_leads, T]``; leads are matched to ``lead_names`` **by
    name** (case-insensitive), so the result is correct regardless of input row
    order. Returns ``[12, T]`` float32 in :data:`TWELVE_LEAD_ORDER`.

    Raises ``ValueError`` if any of the 8 required stored leads is absent from
    ``lead_names`` (surplus leads are ignored).
    """
    sig = np.asarray(signal, dtype=np.float32)
    pos = {str(name).upper(): i for i, name in enumerate(lead_names)}
    missing = [lead for lead in CODE100_STORED_LEADS if lead not in pos]
    if missing:
        raise ValueError(
            f"cannot derive 12-lead signal: stored leads {missing} absent from "
            f"{[str(n).upper() for n in lead_names]}"
        )

    di = sig[pos["DI"]]
    dii = sig[pos["DII"]]
    derived = {
        "DIII": dii - di,
        "AVR": -(di + dii) / 2.0,
        "AVL": di - dii / 2.0,
        "AVF": dii - di / 2.0,
    }

    out = np.empty((len(TWELVE_LEAD_ORDER), sig.shape[1]), dtype=np.float32)
    for i, lead in enumerate(TWELVE_LEAD_ORDER):
        out[i] = derived[lead] if lead in derived else sig[pos[lead]]
    return out


def shard_dir_name(exam_id: int) -> str:
    """Return the shard directory holding ``exam_id`` (e.g. 120000 -> 'S0120000')."""
    return f"S{(exam_id // _SHARD_SPAN) * _SHARD_SPAN:07d}"


@dataclass(frozen=True)
class WfdbHeader:
    fs: float
    fmt: str
    sig_len: int
    sig_name: tuple[str, ...]
    adc_gain: tuple[float, ...]
    baseline: tuple[int, ...]


def read_wfdb_header(record_path: Path) -> WfdbHeader:
    """Parse ``<record_path>.hea``; raise ``ValueError`` for any layout the reader does not cover.

    The reader covers what CODE-100 uses: one ``.dat`` file, format 16 (or
    32) for every signal, one sample per frame, no byte offset or skew, a
    positive gain, and an explicit sample count.
    """
    return parse_wfdb_header(record_path.with_suffix(".hea").read_text(), record_path)


def parse_wfdb_header(text: str, record_path: Path) -> WfdbHeader:
    lines = [line for line in text.splitlines() if line.strip() and not line.startswith("#")]
    record = lines[0].split()
    if len(record) < 4 or "/" in record[1] or "/" in record[2]:
        raise ValueError(f"{record_path}: unsupported WFDB record line {lines[0]!r}")
    n_sig = int(record[1])
    fs = float(record[2])
    sig_len = int(record[3])
    dat_name = f"{record_path.name}.dat"
    names, gains, baselines, fmts = [], [], [], set()
    for line in lines[1 : 1 + n_sig]:
        fields = line.split()
        match = _GAIN_FIELD.fullmatch(fields[2]) if len(fields) >= 9 else None
        if fields[0] != dat_name or fields[1] not in _FORMATS or match is None:
            raise ValueError(f"{record_path}: unsupported WFDB signal line {line!r}")
        fmts.add(fields[1])
        gain = float(match.group(1))
        if not gain > 0:
            raise ValueError(f"{record_path}: unsupported WFDB gain in {line!r}")
        gains.append(gain)
        baselines.append(int(match.group(2)) if match.group(2) is not None else int(fields[4]))
        names.append(" ".join(fields[8:]))
    if len(names) != n_sig or len(fmts) != 1:
        raise ValueError(f"{record_path}: unsupported WFDB signal list in header")
    return WfdbHeader(
        fs=fs,
        fmt=fmts.pop(),
        sig_len=sig_len,
        sig_name=tuple(names),
        adc_gain=tuple(gains),
        baseline=tuple(baselines),
    )


_GAIN_FIELD = re.compile(r"([-+0-9.eE]+)(?:\((-?\d+)\))?(?:/\S+)?")
_FORMATS = {"16": ("<i2", -32768), "32": ("<i4", -2147483648)}


def read_wfdb_signal(record_path: Path, header: WfdbHeader) -> np.ndarray:
    """Physical signal ``[n_sig, sig_len]`` float32, bitwise equal to ``wfdb.rdrecord``.

    Reference: ``wfdb.rdrecord(path).p_signal`` (wfdb 4.3) cast to float32:
    ``(float64(d) - baseline) / adc_gain`` per channel, NaN where the
    stored sample is the format's NaN value.
    """
    dtype, _nan_value = _FORMATS[header.fmt]
    digital = np.fromfile(record_path.with_suffix(".dat"), dtype=dtype)
    return decode_wfdb_signal(digital, header, record_path)


def decode_wfdb_signal(digital: np.ndarray, header: WfdbHeader, record_path: Path) -> np.ndarray:
    n_sig = len(header.sig_name)
    _dtype, nan_value = _FORMATS[header.fmt]
    if digital.size != header.sig_len * n_sig:
        raise ValueError(
            f"{record_path}: .dat holds {digital.size} samples, header says "
            f"{header.sig_len} x {n_sig}"
        )
    digital = digital.reshape(header.sig_len, n_sig)
    physical = digital.astype(np.float64)
    np.subtract(physical, np.array(header.baseline, dtype=np.int64), physical)
    np.divide(physical, np.array(header.adc_gain, dtype=np.float64), physical)
    physical[digital == nan_value] = np.nan
    return np.asarray(physical, dtype=np.float32).T


PACK_INDEX = "index.npz"
_PACK_FIELDS = (
    "exam_id",
    "part",
    "offset",
    "nbytes",
    "fs",
    "fmt",
    "sig_len",
    "names",
    "gain",
    "baseline",
)


@dataclass(frozen=True)
class PackedRecords:
    """WFDB records copied into a pack: headers parsed, ``.dat`` bytes unchanged.

    A pack is a directory with ``parts/<k:05d>.bin`` files that hold the
    ``.dat`` bytes of the records one after another, and :data:`PACK_INDEX`
    with one row per record: the part and byte range of its samples and the
    header fields that :class:`WfdbHeader` holds. ``lead_names`` lists each
    distinct signal-name tuple once; ``names`` indexes it.
    """

    directory: Path
    lead_names: tuple[tuple[str, ...], ...]
    exam_id: np.ndarray
    part: np.ndarray
    offset: np.ndarray
    nbytes: np.ndarray
    fs: np.ndarray
    fmt: np.ndarray
    sig_len: np.ndarray
    names: np.ndarray
    gain: np.ndarray
    baseline: np.ndarray

    @classmethod
    def open(cls, directory: Path) -> PackedRecords:
        with np.load(Path(directory) / PACK_INDEX) as index:
            fields = {name: index[name] for name in _PACK_FIELDS}
            lead_names = tuple(tuple(str(line).split("\t")) for line in index["lead_names"])
        return cls(directory=Path(directory), lead_names=lead_names, **fields)

    def take(self, rows: np.ndarray) -> PackedRecords:
        return PackedRecords(
            directory=self.directory,
            lead_names=self.lead_names,
            **{name: getattr(self, name)[rows] for name in _PACK_FIELDS},
        )

    def header(self, row: int) -> WfdbHeader:
        names = self.lead_names[int(self.names[row])]
        return WfdbHeader(
            fs=float(self.fs[row]),
            fmt=str(int(self.fmt[row])),
            sig_len=int(self.sig_len[row]),
            sig_name=names,
            adc_gain=tuple(float(g) for g in self.gain[row, : len(names)]),
            baseline=tuple(int(b) for b in self.baseline[row, : len(names)]),
        )

    def read(self) -> list[tuple[WfdbHeader, np.ndarray]]:
        spans: dict[int, tuple[int, bytes]] = {}
        for part in np.unique(self.part):
            rows = np.flatnonzero(self.part == part)
            lo = int(self.offset[rows].min())
            hi = int((self.offset[rows] + self.nbytes[rows]).max())
            with open(self.directory / "parts" / f"{int(part):05d}.bin", "rb") as fh:
                data = os.pread(fh.fileno(), hi - lo, lo)
            if len(data) != hi - lo:
                raise ValueError(f"{self.directory}: part {int(part)} ends before byte {hi}")
            spans[int(part)] = (lo, data)
        records = []
        for row in range(len(self.exam_id)):
            header = self.header(row)
            lo, data = spans[int(self.part[row])]
            dtype = np.dtype(_FORMATS[header.fmt][0])
            digital = np.frombuffer(
                data,
                dtype=dtype,
                count=int(self.nbytes[row]) // dtype.itemsize,
                offset=int(self.offset[row]) - lo,
            )
            records.append((header, digital))
        return records


_PACK_READ_THREADS = 8


def pack_records(root_dir: Path, exam_ids: Sequence[int], part_path: Path) -> dict[str, np.ndarray]:
    """Copy the ``_N1`` records of ``exam_ids`` into the part file ``part_path``.

    Exams without an ``_N1`` header are left out. Returns the index rows of
    the copied records; ``names`` holds the signal names joined by tabs.
    """

    def read(exam_id: int) -> tuple[int, WfdbHeader, bytes] | None:
        record_path = Path(root_dir) / shard_dir_name(exam_id) / f"TNMG{exam_id}_N1"
        try:
            text = record_path.with_suffix(".hea").read_text()
        except FileNotFoundError:
            return None
        header = parse_wfdb_header(text, record_path)
        return exam_id, header, record_path.with_suffix(".dat").read_bytes()

    with ThreadPoolExecutor(_PACK_READ_THREADS) as threads:
        records = [r for r in threads.map(read, exam_ids) if r is not None]
    width = max((len(h.sig_name) for _e, h, _d in records), default=0)
    gain = np.zeros((len(records), width), dtype=np.float64)
    baseline = np.zeros((len(records), width), dtype=np.int64)
    offset = np.zeros(len(records), dtype=np.int64)
    nbytes = np.zeros(len(records), dtype=np.int64)
    position = 0
    with open(part_path, "wb") as out:
        for row, (_exam_id, header, data) in enumerate(records):
            out.write(data)
            offset[row], nbytes[row] = position, len(data)
            position += len(data)
            gain[row, : len(header.adc_gain)] = header.adc_gain
            baseline[row, : len(header.baseline)] = header.baseline
    return {
        "exam_id": np.array([e for e, _h, _d in records], dtype=np.int64),
        "offset": offset,
        "nbytes": nbytes,
        "fs": np.array([h.fs for _e, h, _d in records], dtype=np.float64),
        "fmt": np.array([int(h.fmt) for _e, h, _d in records], dtype=np.uint8),
        "sig_len": np.array([h.sig_len for _e, h, _d in records], dtype=np.int64),
        "names": np.array(["\t".join(h.sig_name) for _e, h, _d in records], dtype=object),
        "gain": gain,
        "baseline": baseline,
    }


def write_pack(
    root_dir: Path, exam_ids: Sequence[int], directory: Path, map_fn: Callable = map
) -> PackedRecords:
    """Pack the ``_N1`` records of ``exam_ids`` into the new directory ``directory``.

    ``map_fn`` runs :func:`pack_records` over slices of ``exam_ids``, one part
    file per slice; pass a process pool's ``map`` to copy in parallel.
    """
    directory = Path(directory)
    (directory / "parts").mkdir(parents=True)
    exam_ids = [int(e) for e in exam_ids]
    slices = [exam_ids[i : i + _SCAN_SLICE] for i in range(0, len(exam_ids), _SCAN_SLICE)]
    parts = list(
        map_fn(
            pack_records,
            [Path(root_dir)] * len(slices),
            slices,
            [directory / "parts" / f"{k:05d}.bin" for k in range(len(slices))],
        )
    )
    width = max((p["gain"].shape[1] for p in parts), default=0)
    lead_names, names = np.unique(
        np.concatenate([p["names"] for p in parts]).astype(str), return_inverse=True
    )
    np.savez(
        directory / PACK_INDEX,
        exam_id=np.concatenate([p["exam_id"] for p in parts]),
        part=np.repeat(np.arange(len(parts), dtype=np.int32), [len(p["exam_id"]) for p in parts]),
        offset=np.concatenate([p["offset"] for p in parts]),
        nbytes=np.concatenate([p["nbytes"] for p in parts]),
        fs=np.concatenate([p["fs"] for p in parts]),
        fmt=np.concatenate([p["fmt"] for p in parts]),
        sig_len=np.concatenate([p["sig_len"] for p in parts]),
        names=names.astype(np.int32),
        gain=np.concatenate([_pad(p["gain"], width) for p in parts]),
        baseline=np.concatenate([_pad(p["baseline"], width) for p in parts]),
        lead_names=lead_names,
    )
    return PackedRecords.open(directory)


def _pad(values: np.ndarray, width: int) -> np.ndarray:
    return np.pad(values, ((0, 0), (0, width - values.shape[1])))


@dataclass(frozen=True)
class Code100Block:
    root_dir: Path
    exam_ids: tuple[int, ...]
    patient_ids: tuple[str, ...]
    labels: np.ndarray
    packed: PackedRecords | None = None

    def __len__(self) -> int:
        return len(self.exam_ids)

    def take(self, indices: Sequence[int]) -> Code100Block:
        rows = np.asarray(indices, dtype=np.int64)
        return Code100Block(
            root_dir=self.root_dir,
            exam_ids=tuple(self.exam_ids[i] for i in indices),
            patient_ids=tuple(self.patient_ids[i] for i in indices),
            labels=self.labels[rows],
            packed=None if self.packed is None else self.packed.take(rows),
        )

    def _records(self) -> Iterator[tuple[WfdbHeader, np.ndarray]]:
        if self.packed is not None:
            for exam_id, (header, digital) in zip(self.exam_ids, self.packed.read(), strict=True):
                record_path = self.root_dir / shard_dir_name(exam_id) / f"TNMG{exam_id}_N1"
                yield header, decode_wfdb_signal(digital, header, record_path)
            return
        for exam_id in self.exam_ids:
            record_path = self.root_dir / shard_dir_name(exam_id) / f"TNMG{exam_id}_N1"
            header = read_wfdb_header(record_path)
            yield header, read_wfdb_signal(record_path, header)

    def load(self) -> list[ExamSample]:
        samples = []
        for exam_id, patient_id, labels, (header, stored) in zip(
            self.exam_ids, self.patient_ids, self.labels, self._records(), strict=True
        ):
            samples.append(
                ExamSample(
                    exam_id=str(exam_id),
                    patient_id=patient_id,
                    strat_fold=-1,
                    labels=labels.copy(),
                    label_names=CODE_6CLASS_LABEL_NAMES,
                    label_taxonomy=CODE100_LABEL_TAXONOMY,
                    signal=derive_twelve_lead(stored, header.sig_name),
                    sampling_rate=round(header.fs),
                )
            )
        return samples


_SCAN_OK = 0
_SCAN_MISSING = 1
_SCAN_OFF_RATE = 2
_SCAN_BAD_LEADS = 3


def scan_records(
    root_dir: Path, exam_ids: Sequence[int], sampling_rate: int | None
) -> tuple[list[int], dict[int, str]]:
    status: list[int] = []
    lead_errors: dict[int, str] = {}
    for exam_id in exam_ids:
        record_path = Path(root_dir) / shard_dir_name(exam_id) / f"TNMG{exam_id}_N1"
        if not record_path.with_suffix(".hea").exists():
            status.append(_SCAN_MISSING)
            continue
        header = read_wfdb_header(record_path)
        if sampling_rate is not None and round(header.fs) != sampling_rate:
            status.append(_SCAN_OFF_RATE)
            continue
        missing = [lead for lead in CODE100_STORED_LEADS if lead not in _upper(header.sig_name)]
        if missing:
            status.append(_SCAN_BAD_LEADS)
            lead_errors[exam_id] = (
                f"cannot derive 12-lead signal: stored leads {missing} absent from "
                f"{[str(n).upper() for n in header.sig_name]}"
            )
            continue
        status.append(_SCAN_OK)
    return status, lead_errors


def _upper(names: Sequence[str]) -> set[str]:
    return {str(name).upper() for name in names}


def _scan_packed(
    packed: PackedRecords,
    root_dir: Path,
    exam_ids: Sequence[int],
    rows: np.ndarray,
    sampling_rate: int | None,
) -> tuple[list[int], dict[int, str]]:
    lead_errors_by_names = {}
    for i, names in enumerate(packed.lead_names):
        missing = [lead for lead in CODE100_STORED_LEADS if lead not in _upper(names)]
        if missing:
            lead_errors_by_names[i] = (
                f"cannot derive 12-lead signal: stored leads {missing} absent from "
                f"{[str(n).upper() for n in names]}"
            )
    status: list[int] = []
    lead_errors: dict[int, str] = {}
    for exam_id, row in zip(exam_ids, rows.tolist(), strict=True):
        if row < 0:
            if (root_dir / shard_dir_name(exam_id) / f"TNMG{exam_id}_N1.hea").exists():
                raise ValueError(
                    f"{packed.directory}: exam {exam_id} has a WFDB record in {root_dir} "
                    "but is not in the pack; the pack is partial or stale"
                )
            status.append(_SCAN_MISSING)
        elif sampling_rate is not None and round(float(packed.fs[row])) != sampling_rate:
            status.append(_SCAN_OFF_RATE)
        elif int(packed.names[row]) in lead_errors_by_names:
            status.append(_SCAN_BAD_LEADS)
            lead_errors[exam_id] = lead_errors_by_names[int(packed.names[row])]
        else:
            status.append(_SCAN_OK)
    return status, lead_errors


_SCAN_SLICE = 4096


class Code100Loader:
    def __init__(
        self,
        root_dir: Path,
        sampling_rate: int | None,
        limit_exams: int | None = None,
        packed_dir: Path | None = None,
    ) -> None:
        self.root_dir = Path(root_dir)
        self.sampling_rate = sampling_rate
        self.limit_exams = limit_exams
        self.packed_dir = None if packed_dir is None else Path(packed_dir)
        self._annotations_path = self.root_dir / "annotations.csv"
        self._df = None

    def _load_annotations(self):
        import pandas as pd

        if self._df is None:
            if not self._annotations_path.exists():
                raise FileNotFoundError(f"CODE-100 annotations not found: {self._annotations_path}")
            usecols = ["id_exam", "id_patient", *CODE_6CLASS_LABEL_NAMES]
            df = pd.read_csv(self._annotations_path, usecols=usecols)
            if self.limit_exams is not None:
                df = df.head(int(self.limit_exams))
            self._df = df.reset_index(drop=True)
        return self._df

    def __len__(self) -> int:
        return len(self._load_annotations())

    def scan(self, map_fn: Callable = map) -> Code100Block:
        """All exams the loader yields, in annotation order, as one block.

        ``map_fn`` runs :func:`scan_records` over slices of the annotations;
        pass a process pool's ``map`` to read the headers in parallel. Annotated
        exams whose ``_N1`` record is missing, has another rate, or lacks a
        stored lead are left out and counted in one warning. With a
        ``packed_dir``, the headers come from the pack and ``map_fn`` is not used.
        """
        import pandas as pd

        df = self._load_annotations()
        exam_ids = [int(e) for e in df["id_exam"].to_numpy()]
        patient_ids = df["id_patient"].to_numpy()
        context = f"CODE-100 annotations {self._annotations_path}"
        labels_all = np.column_stack(
            [
                validate_label_matrix(
                    df[[name]].to_numpy(),
                    num_exams=len(df),
                    num_classes=1,
                    context=f"{context} column {name!r}",
                )
                for name in CODE_6CLASS_LABEL_NAMES
            ]
        )
        packed = None
        rows = np.empty(0, dtype=np.int64)
        if self.packed_dir is None:
            slices = [exam_ids[i : i + _SCAN_SLICE] for i in range(0, len(exam_ids), _SCAN_SLICE)]
            scans = map_fn(
                scan_records,
                [self.root_dir] * len(slices),
                slices,
                [self.sampling_rate] * len(slices),
            )
        else:
            packed = PackedRecords.open(self.packed_dir)
            rows = pd.Index(packed.exam_id).get_indexer(exam_ids)
            scans = [_scan_packed(packed, self.root_dir, exam_ids, rows, self.sampling_rate)]
        status: list[int] = []
        for part_status, part_errors in scans:
            status.extend(part_status)
            for exam_id, message in part_errors.items():
                logger.warning(
                    "CODE-100: skipping exam %d with unexpected leads: %s", exam_id, message
                )
        status_arr = np.asarray(status, dtype=np.int8)
        keep = np.flatnonzero(status_arr == _SCAN_OK)
        n_missing = int(np.sum(status_arr == _SCAN_MISSING))
        n_off_rate = int(np.sum(status_arr == _SCAN_OFF_RATE))
        n_bad_leads = int(np.sum(status_arr == _SCAN_BAD_LEADS))
        if n_missing or n_off_rate or n_bad_leads:
            logger.warning(
                "CODE-100: skipped %d/%d annotated exams "
                "(%d missing _N1 record, %d off-rate (!= %s Hz), %d unexpected lead set)",
                n_missing + n_off_rate + n_bad_leads,
                len(df),
                n_missing,
                n_off_rate,
                self.sampling_rate,
                n_bad_leads,
            )
        return Code100Block(
            root_dir=self.root_dir,
            exam_ids=tuple(exam_ids[i] for i in keep),
            patient_ids=tuple(str(int(patient_ids[i])) for i in keep),
            labels=labels_all[keep],
            packed=None if packed is None else packed.take(rows[keep]),
        )

    def __iter__(self) -> Iterator[ExamSample]:
        yield from self.scan().load()
