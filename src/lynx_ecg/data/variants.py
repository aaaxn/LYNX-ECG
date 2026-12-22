"""Source-variant registry for raw ECG datasets."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class SourceVariant:
    dataset_source: str
    source_variant: str
    sampling_rate: int | None
    relative_path: str


_REGISTRY: tuple[SourceVariant, ...] = (
    SourceVariant("ptbxl", "500hz", 500, "ptbxl/physionet.org/files/ptb-xl/1.0.3/records500"),
    SourceVariant("ptbxl", "100hz", 100, "ptbxl/physionet.org/files/ptb-xl/1.0.3/records100"),
    SourceVariant("code15", "filtered_400hz", 400, "code15/code15_filtered.hdf5"),
    SourceVariant("code15", "filtered_100hz", 100, "code15/code15_filtered_100hz.hdf5"),
    SourceVariant("code15", "raw_400hz", 400, "code15/code15_raw.hdf5"),
    SourceVariant("codetest", "raw_400hz", 400, "code15/codetest_raw.hdf5"),
    SourceVariant("code100", "wfdb_300hz", 300, "code100"),
    SourceVariant("code100", "wfdb", None, "code100"),
)
_BY_KEY = {(sv.dataset_source, sv.source_variant): sv for sv in _REGISTRY}


def get_datasets_root() -> Path:
    """Return ``$ECG_DATASETS_ROOT``."""
    if not (root := os.environ.get("ECG_DATASETS_ROOT")):
        raise RuntimeError("ECG_DATASETS_ROOT is not set")
    return Path(root)


def get_source_variant(dataset_source: str, source_variant: str) -> SourceVariant:
    if (sv := _BY_KEY.get((dataset_source, source_variant))) is not None:
        return sv
    valid = [v.source_variant for v in _REGISTRY if v.dataset_source == dataset_source]
    if not valid:
        raise ValueError(f"Unknown dataset_source={dataset_source!r}")
    raise ValueError(
        f"Unknown source_variant={source_variant!r} for {dataset_source!r}; valid: {valid}"
    )


def validate_source_variant(
    dataset_source: str, source_variant: str, sampling_rate: int | None
) -> None:
    sv = get_source_variant(dataset_source, source_variant)
    if sv.sampling_rate != sampling_rate:
        raise ValueError(
            f"source_variant={source_variant!r} requires sampling_rate={sv.sampling_rate}, got {sampling_rate}"
        )


def resolve_source_path(dataset_source: str, source_variant: str) -> Path:
    return get_datasets_root() / get_source_variant(dataset_source, source_variant).relative_path
