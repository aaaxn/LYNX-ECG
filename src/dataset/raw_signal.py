"""Load the full preprocessed 12-lead waveform for one exam of a built dataset.

Every source maps its own ``exam_id`` to a record by identity, not position:
code15/codetest by looking the id up in the raw file's ``exam_id`` array,
code100 by WFDB shard + 12-lead derivation, PTB-XL by ``ecg_id`` lookup in
``ptbxl_database.csv``.

The preprocessing (band-pass, resample, ``p95_lead_median`` amplitude
normalisation) is read from the graph HDF5's ``config_json`` root attribute and
driven through the same :func:`dataset.builder._prepare_compact_signal` the
``compact_nodes_v2`` build used, so the returned waveform is on the exact scale
of ``node_y_q / amplitude_quant_scale``.
"""

from __future__ import annotations

import functools
import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import h5py
import numpy as np

from config.models import DatasetConfig, normalize_legacy_config_payload
from dataset.builder import _prepare_compact_signal
from dataset.loaders import ExamSample
from dataset.sources import resolve_source_path

if TYPE_CHECKING:
    import pandas as pd

__all__ = ["ExamSignal", "load_preprocessed_exam_signal"]

_EXAM_SCALE_RTOL = 1e-4


@functools.lru_cache(maxsize=4)
def _ptbxl_metadata(release_dir: str) -> pd.DataFrame:
    import pandas as pd

    return pd.read_csv(Path(release_dir) / "ptbxl_database.csv", index_col="ecg_id")


@dataclass(frozen=True)
class ExamSignal:
    """One exam's preprocessed 12-lead waveform, aligned to the graph's scale.

    - ``signal`` ``[n_leads, n_samples]``: preprocessed amplitude, leads-first,
      at ``sampling_rate`` Hz, from the same pipeline (filter → resample →
      amplitude normalisation) the graph nodes were built from.
    - ``sampling_rate``: the preprocessed rate; equals the graph HDF5's
      ``sampling_rate`` root attribute, so ``beat_start`` / ``beat_rpeak`` /
      ``node_t_sample`` offsets index directly into ``signal``.
    - ``exam_id``: the source exam identifier (string) this signal belongs to.
    - ``dataset_source`` / ``source_variant``: provenance from the build config.
    """

    exam_id: str
    signal: np.ndarray
    sampling_rate: int
    dataset_source: str
    source_variant: str


def _decode_str(value: object) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return str(value)


def _ptbxl_release_dir(source_variant: str) -> Path:
    """PTB-XL variants point at ``<release>/records{100,500}``; metadata lives one up."""
    return resolve_source_path("ptbxl", source_variant).parent


def _load_raw_twelve_lead(
    dataset_source: str,
    source_variant: str,
    exam_id: str,
    native_sampling_rate: int,
) -> np.ndarray:
    """Return the raw ``[12, n_samples]`` float32 waveform of ``exam_id``."""
    if dataset_source in ("code15", "codetest"):
        raw_path = resolve_source_path(dataset_source, source_variant)
        with h5py.File(raw_path, "r") as raw_h5:
            raw_exam_ids = np.asarray(raw_h5["exam_id"][:])
            matches = np.flatnonzero(raw_exam_ids == int(exam_id))
            if matches.size == 0:
                raise ValueError(f"exam_id {exam_id!r} not found in raw source {raw_path.name}")
            if matches.size > 1:
                raise ValueError(
                    f"exam_id {exam_id!r} appears {matches.size} times in raw source {raw_path.name}"
                )
            row_idx = int(matches[0])
            signal_key = "tracings" if "tracings" in raw_h5 else "signal"
            raw_chunk = np.asarray(raw_h5[signal_key][row_idx : row_idx + 1], dtype=np.float32)
        return np.transpose(raw_chunk, (0, 2, 1))[0]

    if dataset_source == "code100":
        from dataset.loaders.code100 import (
            derive_twelve_lead,
            read_wfdb_header,
            read_wfdb_signal,
            shard_dir_name,
        )

        root = resolve_source_path(dataset_source, source_variant)
        record_path = root / shard_dir_name(int(exam_id)) / f"TNMG{int(exam_id)}_N1"
        header = read_wfdb_header(record_path)
        _check_native_rate(round(float(header.fs)), native_sampling_rate, exam_id)
        stored = read_wfdb_signal(record_path, header)
        return np.asarray(derive_twelve_lead(stored, header.sig_name), dtype=np.float32)

    if dataset_source == "ptbxl":
        import wfdb

        release_dir = _ptbxl_release_dir(source_variant)
        df = _ptbxl_metadata(str(release_dir))
        filename_col = "filename_lr" if native_sampling_rate <= 100 else "filename_hr"
        rel = str(df.loc[int(exam_id), filename_col])
        record = wfdb.rdrecord(str((release_dir / rel).with_suffix("")))
        _check_native_rate(round(float(record.fs)), native_sampling_rate, exam_id)
        return np.asarray(record.p_signal, dtype=np.float32).T

    raise ValueError(f"unsupported dataset_source={dataset_source!r} for raw-signal loading")


def _check_native_rate(record_fs: int, config_fs: int, exam_id: str) -> None:
    if record_fs != config_fs:
        raise ValueError(
            f"exam {exam_id!r}: WFDB record sampling rate {record_fs} Hz != build "
            f"config sampling rate {config_fs} Hz. This is probably the "
            f"wrong record for this exam_id."
        )


def _build_config(graph_h5: h5py.File) -> DatasetConfig:
    payload = json.loads(_decode_str(graph_h5.attrs["config_json"]))
    return DatasetConfig.model_validate(normalize_legacy_config_payload(payload))


def load_preprocessed_exam_signal(graph_h5: h5py.File, exam_idx: int) -> ExamSignal:
    """Return the preprocessed 12-lead waveform for ``exam_idx`` of ``graph_h5``.

    Parameters
    ----------
    graph_h5:
        Open ``compact_nodes_v2`` graph HDF5.
    exam_idx:
        Zero-based exam index (row into ``graph_h5['exam_id']`` / ``exam_labels``).

    Raises
    ------
    ValueError
        If the preprocessed rate disagrees with the file's ``sampling_rate``
        attribute, or the recomputed per-exam amplitude scale disagrees with the
        stored ``exam_scale`` (the raw record is not the one the graph was built
        from, or the preprocessing drifted).
    """
    n_exams = int(graph_h5["exam_id"].shape[0])
    if not 0 <= exam_idx < n_exams:
        raise IndexError(f"exam_idx {exam_idx} out of range [0, {n_exams})")
    config = _build_config(graph_h5)
    native_sampling_rate = int(
        config.sampling_rate
        if config.sampling_rate is not None
        else graph_h5["exam_source_sampling_rate"][exam_idx]
    )
    exam_id = _decode_str(graph_h5["exam_id"][exam_idx])
    raw_signal = _load_raw_twelve_lead(
        config.dataset_source, config.source_variant, exam_id, native_sampling_rate
    )

    sample = ExamSample(
        exam_id=exam_id,
        patient_id="unknown",
        strat_fold=-1,
        labels=np.zeros(0, dtype=np.uint8),
        label_names=(),
        label_taxonomy="unused",
        signal=raw_signal,
        sampling_rate=native_sampling_rate,
    )
    signal, _lead_finite, fs, exam_scale = _prepare_compact_signal(sample, config)

    graph_fs = int(graph_h5.attrs["sampling_rate"])
    if fs != graph_fs:
        raise ValueError(
            f"preprocessed sampling rate {fs} Hz != graph HDF5 sampling_rate attr "
            f"{graph_fs} Hz, build config / graph mismatch"
        )
    if "exam_scale" in graph_h5:
        stored_scale = float(graph_h5["exam_scale"][exam_idx])
        if not np.isclose(exam_scale, stored_scale, rtol=_EXAM_SCALE_RTOL, atol=0.0):
            raise ValueError(
                f"exam {exam_id!r}: recomputed amplitude scale {exam_scale!r} != stored "
                f"exam_scale {stored_scale!r}; raw record does not match the built graph"
            )

    return ExamSignal(
        exam_id=exam_id,
        signal=np.asarray(signal, dtype=np.float32),
        sampling_rate=fs,
        dataset_source=config.dataset_source,
        source_variant=config.source_variant,
    )
