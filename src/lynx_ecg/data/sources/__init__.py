"""Streaming loaders for raw ECG datasets."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from lynx_ecg.data.variants import get_source_variant, resolve_source_path

CODE_6CLASS_LABEL_NAMES: tuple[str, ...] = ("1dAVb", "RBBB", "LBBB", "SB", "AF", "ST")


@dataclass(frozen=True)
class ExamSample:
    """One exam streamed from a source."""

    exam_id: str
    patient_id: str
    strat_fold: int
    labels: np.ndarray
    label_names: tuple[str, ...]
    label_taxonomy: str
    signal: np.ndarray
    sampling_rate: int


def iter_samples(loader: Any) -> Iterator[ExamSample]:
    """Yield every ``ExamSample`` from any loader returned by :func:`get_loader`."""
    return iter(loader.scan().load()) if hasattr(loader, "scan") else iter(loader)


def get_loader(
    dataset_source: str,
    source_variant: str,
    *,
    limit_exams: int | None = None,
    ptbxl_label_mapping: str = "superclass5",
    packed_dir: Path | None = None,
) -> Any:
    """Resolve and instantiate the loader for the given source/variant."""
    sv = get_source_variant(dataset_source, source_variant)
    path = resolve_source_path(dataset_source, source_variant)
    if sv.dataset_source == "code100":
        from lynx_ecg.data.sources.code100 import Code100Loader

        return Code100Loader(path, sv.sampling_rate, limit_exams=limit_exams, packed_dir=packed_dir)
    if packed_dir is not None:
        raise ValueError(f"{sv.dataset_source}: only code100 reads a packed source")
    if sv.sampling_rate is None:
        raise ValueError(f"{sv.dataset_source}/{sv.source_variant}: only code100 can be mixed-rate")
    if sv.dataset_source == "ptbxl":
        from lynx_ecg.data.sources.ptbxl import PTBXLLoader

        return PTBXLLoader(
            path.parent,
            sv.sampling_rate,
            limit_exams=limit_exams,
            label_mapping=ptbxl_label_mapping,
        )
    from lynx_ecg.data.sources.code15 import Code15Loader

    return Code15Loader(path, sv.dataset_source, sv.sampling_rate, limit_exams=limit_exams)


__all__ = ["CODE_6CLASS_LABEL_NAMES", "ExamSample", "get_loader", "iter_samples"]
