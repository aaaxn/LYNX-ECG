"""Load the full preprocessed 12-lead waveform for one exam of a built dataset."""

from __future__ import annotations

import functools
import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import h5py
import numpy as np

from lynx_ecg.config.dataset import DatasetConfig
from lynx_ecg.data.exam import prepare_signal
from lynx_ecg.data.schema import decode_vlen_str
from lynx_ecg.data.variants import resolve_source_path

if TYPE_CHECKING:
    import pandas as pd

__all__ = ["ExamSignal", "load_exam_signal"]
_EXAM_SCALE_RTOL = 1e-4


@functools.lru_cache(maxsize=4)
def _ptbxl_metadata(release_dir: str) -> pd.DataFrame:
    import pandas as pd

    return pd.read_csv(Path(release_dir) / "ptbxl_database.csv", index_col="ecg_id")


@dataclass(frozen=True)
class ExamSignal:
    """One exam's preprocessed 12-lead waveform aligned to the graph HDF5's scale."""

    exam_id: str
    signal: np.ndarray
    sampling_rate: int
    dataset_source: str
    source_variant: str


def _load_raw_twelve_lead(
    dataset_source: str, source_variant: str, exam_id: str, native_sampling_rate: int
) -> np.ndarray:
    """Return the raw ``[12, n_samples]`` float32 waveform of ``exam_id``."""
    raw_path = resolve_source_path(dataset_source, source_variant)
    if dataset_source in ("code15", "codetest"):
        with h5py.File(raw_path, "r") as raw_h5:
            matches = np.flatnonzero(np.asarray(raw_h5["exam_id"][:]) == int(exam_id))
            if matches.size != 1:
                msg = f"found {matches.size} times" if matches.size else "not found"
                raise ValueError(f"exam_id {exam_id!r} {msg} in {raw_path.name}")
            key = "tracings" if "tracings" in raw_h5 else "signal"
            return np.asarray(raw_h5[key][int(matches[0])], dtype=np.float32).T

    if dataset_source == "code100":
        from lynx_ecg.data.sources.code100 import read_twelve_lead

        sig, record_fs = read_twelve_lead(raw_path, int(exam_id))
    elif dataset_source == "ptbxl":
        import wfdb

        rel_dir = raw_path.parent
        col = "filename_lr" if native_sampling_rate <= 100 else "filename_hr"
        rel = str(_ptbxl_metadata(str(rel_dir)).loc[int(exam_id), col])
        rec = wfdb.rdrecord(str((rel_dir / rel).with_suffix("")))
        sig, record_fs = np.asarray(rec.p_signal, dtype=np.float32).T, round(float(rec.fs))
    else:
        raise ValueError(f"unsupported dataset_source={dataset_source!r}")

    if record_fs != native_sampling_rate:
        raise ValueError(
            f"exam {exam_id!r}: wrong record rate {record_fs} != {native_sampling_rate} Hz"
        )
    return sig


def load_exam_signal(graph_h5: h5py.File, exam_idx: int) -> ExamSignal:
    """Return the preprocessed 12-lead waveform for ``exam_idx`` of ``graph_h5``."""
    n_exams = int(graph_h5["exam_id"].shape[0])
    if not 0 <= exam_idx < n_exams:
        raise IndexError(f"exam_idx {exam_idx} out of range [0, {n_exams})")
    cfg = DatasetConfig.model_validate(json.loads(decode_vlen_str(graph_h5.attrs["config_json"])))
    native_fs = int(
        cfg.sampling_rate
        if cfg.sampling_rate is not None
        else graph_h5["exam_source_sampling_rate"][exam_idx]
    )
    exam_id = decode_vlen_str(graph_h5["exam_id"][exam_idx])
    raw = _load_raw_twelve_lead(cfg.dataset_source, cfg.source_variant, exam_id, native_fs)
    sf = cfg.signal_filter
    signal, _, fs, scale = prepare_signal(
        raw,
        native_fs,
        graph_leads=cfg.graph_leads,
        signal_filter=(sf.highpass_hz, sf.lowpass_hz, sf.order) if sf else None,
        resample_to_hz=cfg.resample_to_hz,
        normalize=cfg.amplitude_normalization is not None,
    )
    if fs != (graph_fs := int(graph_h5.attrs["sampling_rate"])):
        raise ValueError(f"preprocessed rate {fs} Hz != graph sampling_rate attr {graph_fs} Hz")
    if "exam_scale" in graph_h5 and not np.isclose(
        scale, stored := float(graph_h5["exam_scale"][exam_idx]), rtol=_EXAM_SCALE_RTOL, atol=0.0
    ):
        raise ValueError(f"exam {exam_id!r}: raw record does not match stored scale {stored!r}")
    return ExamSignal(exam_id, signal, fs, cfg.dataset_source, cfg.source_variant)
