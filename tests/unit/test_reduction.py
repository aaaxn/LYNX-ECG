from __future__ import annotations

import numpy as np
import pytest

from config.models import NodeReductionConfig
from dataset.qc import QcContract
from dataset.reduction import (
    Beat,
    LeadPrep,
    build_reducer,
)

pytestmark = pytest.mark.unit


def _cfg(d: dict) -> NodeReductionConfig:
    return NodeReductionConfig.model_validate(d)


def _qrs_like(n: int, r_idx: int | None = None) -> np.ndarray:
    r = n // 2 if r_idx is None else r_idx
    x = np.arange(n, dtype=np.float32)
    return np.exp(-((x - r) ** 2) / 8.0).astype(np.float32)


def test_qc_contract_none_expects_all():
    beat = Beat(seg=_qrs_like(40), r_peak_local_idx=20)
    contract = build_reducer(_cfg({"method": "none"})).qc_contract(beat)
    assert contract == QcContract(expected_count=40)


def test_qc_contract_fixed_count_uses_min_of_target_and_n():
    reducer = build_reducer(_cfg({"method": "uniform", "uniform": {"target_nodes": 30}}))
    assert reducer.qc_contract(Beat(seg=_qrs_like(100), r_peak_local_idx=50)) == QcContract(
        expected_count=30
    )
    assert reducer.qc_contract(Beat(seg=_qrs_like(20), r_peak_local_idx=10)) == QcContract(
        expected_count=20
    )


def test_prepare_lead_turning_points_filters_and_resolves_gap():
    reducer = build_reducer(
        _cfg(
            {"method": "turning_points", "turning_points": {"cutoff_hz": 40.0, "max_gap_ms": 80.0}}
        )
    )
    signal = _qrs_like(300, r_idx=150)
    prep = reducer.prepare_lead(signal, sampling_rate=300)
    assert isinstance(prep, LeadPrep)
    assert prep.filtered is not None
    assert prep.filtered.shape == signal.shape
    assert prep.filtered.dtype == np.float32
    assert prep.max_gap_samples == 24
