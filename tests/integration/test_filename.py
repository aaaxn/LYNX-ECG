from __future__ import annotations

from pathlib import Path

import pytest

from config.models import DatasetConfig, load_config
from dataset.filename import derive_dataset_filename

pytestmark = pytest.mark.integration


def test_compact_v2_filename() -> None:
    cfg = DatasetConfig.model_validate(
        {
            "dataset_source": "ptbxl",
            "source_variant": "500hz",
            "sampling_rate": 500,
            "graph_leads": [0, 1, 11],
        }
    )
    assert derive_dataset_filename(cfg) == (
        "ptbxl__vw_pip__k20-p3-l2__500hz__natural__compactv2-q256-pr0p5__leads-0-1-11.h5"
    )


def test_smoke_preset_filename() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    cfg = load_config(repo_root / "configs" / "dataset" / "smoke" / "ptbxl_vw_pip_smoke_200.json")
    assert derive_dataset_filename(cfg) == (
        "ptbxl__vw_pip__k20-p3-l2__500hz__code6strict__bp0p5-40hz-o4__resample-300hz"
        "__norm-p95med__natural__compactv2-q256-pr0p5__leads-0-1-2-3-4-5-6-7-8-9-10-11__limit-200.h5"
    )
