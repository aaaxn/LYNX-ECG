from __future__ import annotations

from pathlib import Path

import pytest

from config.models import DatasetConfig
from dataset.filename import (
    derive_dataset_filename,
)

pytestmark = pytest.mark.integration


def _cfg(**overrides) -> DatasetConfig:
    base = {
        "dataset_source": "ptbxl",
        "source_variant": "500hz",
        "sampling_rate": 500,
        "graph_leads": [0, 1, 11],
        "node_reduction": {
            "method": "uniform",
            "uniform": {"target_nodes": 30},
        },
    }
    base.update(overrides)
    return DatasetConfig.model_validate(base)


def test_uniform_filename():
    cfg = _cfg(node_reduction={"method": "uniform", "uniform": {"target_nodes": 30}})
    assert derive_dataset_filename(cfg) == ("ptbxl__uniform__k30__500hz__natural__leads-0-1-11.h5")


def test_smoke_preset_filename():
    repo_root = Path(__file__).resolve().parents[2]
    from config.models import load_config

    cfg = load_config(repo_root / "configs" / "dataset" / "smoke" / "ptbxl_tp_smoke_200.json")
    name = derive_dataset_filename(cfg)
    assert (
        name
        == "ptbxl__turning_points__40hz-original-mgap80ms__500hz__code6strict__bp0p5-40hz-o4__resample-300hz__norm-p95med__natural__leads-0-1-2-3-4-5-6-7-8-9-10-11__limit-200.h5"
    )
