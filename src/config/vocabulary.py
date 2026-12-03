"""Shared literal vocabularies used by config and runtime modules."""

from typing import Literal

BeatEncoder = Literal["gine", "gcn", "gin", "gatv2"]
RPeakPolarityMode = Literal["auto", "positive", "negative"]
SplitName = Literal["split_paper", "split_patient_free", "split_normal"]
FileSplitName = Literal["split_paper", "split_patient_free"]

__all__ = [
    "BeatEncoder",
    "FileSplitName",
    "RPeakPolarityMode",
    "SplitName",
]
