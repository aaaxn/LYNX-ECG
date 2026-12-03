from __future__ import annotations

from pathlib import Path

import pytest

from config.models import DatasetConfig
from dataset.filename import (
    derive_dataset_filename,
    derive_output_path,
    derive_reports_dir,
)

pytestmark = pytest.mark.integration


def _cfg(**overrides) -> DatasetConfig:
    base = {
        "dataset_source": "ptbxl",
        "source_variant": "500hz",
        "sampling_rate": 500,
        "graph_leads": [0, 1, 11],
        "node_reduction": {
            "method": "pip_anchored",
            "pip_anchored": {"target_nodes": 30},
        },
    }
    base.update(overrides)
    return DatasetConfig.model_validate(base)


def test_pip_anchored_filename():
    cfg = _cfg()
    name = derive_dataset_filename(cfg)
    assert name == ("ptbxl__pip_anchored__k30__500hz__natural__leads-0-1-11.h5")


def test_uniform_filename():
    cfg = _cfg(node_reduction={"method": "uniform", "uniform": {"target_nodes": 30}})
    assert derive_dataset_filename(cfg) == ("ptbxl__uniform__k30__500hz__natural__leads-0-1-11.h5")


def test_resample_token_present_after_variant():
    cfg = _cfg(resample_to_hz=300)
    assert derive_dataset_filename(cfg) == (
        "ptbxl__pip_anchored__k30__500hz__resample-300hz__natural__leads-0-1-11.h5"
    )


def test_signal_filter_token_present_after_variant_before_resample():
    cfg = _cfg(
        signal_filter={"highpass_hz": 0.5, "lowpass_hz": 40.0, "order": 4},
        resample_to_hz=300,
    )
    assert derive_dataset_filename(cfg) == (
        "ptbxl__pip_anchored__k30__500hz__bp0p5-40hz-o4__resample-300hz__natural__leads-0-1-11.h5"
    )


def test_normalization_token_present_after_resample_before_graph():
    cfg = _cfg(
        signal_filter={"highpass_hz": 0.5, "lowpass_hz": 40.0, "order": 4},
        resample_to_hz=300,
        amplitude_normalization={"method": "p95_lead_median"},
    )
    assert derive_dataset_filename(cfg) == (
        "ptbxl__pip_anchored__k30__500hz__bp0p5-40hz-o4__resample-300hz__norm-p95med__"
        "natural__leads-0-1-11.h5"
    )


def test_normalization_token_present_without_filter_or_resample():
    cfg = _cfg(amplitude_normalization={"method": "p95_lead_median"})
    assert derive_dataset_filename(cfg) == (
        "ptbxl__pip_anchored__k30__500hz__norm-p95med__natural__leads-0-1-11.h5"
    )


def test_none_uses_kall():
    cfg = _cfg(node_reduction={"method": "none"})
    assert "__kall__" in derive_dataset_filename(cfg)


def test_smoke_includes_limit_token():
    cfg = _cfg(limit_exams=100)
    name = derive_dataset_filename(cfg)
    assert "__limit-100.h5" in name


def test_lead_order_does_not_change_filename():
    a = _cfg(graph_leads=[11, 0, 1])
    b = _cfg(graph_leads=[0, 1, 11])
    assert derive_dataset_filename(a) == derive_dataset_filename(b)


def test_output_path_under_graph_datasets(tmp_path):
    cfg = _cfg()
    p = derive_output_path(cfg, repo_root=tmp_path)
    assert p == tmp_path / "graph_datasets" / "ptbxl" / derive_dataset_filename(cfg)


def test_output_path_explicit_override(tmp_path):
    custom = tmp_path / "custom" / "out.h5"
    cfg = _cfg(output_path=str(custom))
    p = derive_output_path(cfg, repo_root=tmp_path)
    assert p == custom


def test_reports_dir_under_reports(tmp_path):
    cfg = _cfg()
    rd = derive_reports_dir(cfg, repo_root=tmp_path)
    assert rd == tmp_path / "reports" / "ptbxl__pip_anchored__k30__500hz__natural__leads-0-1-11"


def test_code15_filename_format():
    cfg = _cfg(dataset_source="code15", source_variant="filtered_400hz", sampling_rate=400)
    name = derive_dataset_filename(cfg)
    assert "code15__pip_anchored__k30__filtered_400hz__natural__" in name


def test_smoke_preset_filename():
    repo_root = Path(__file__).resolve().parents[2]
    from config.models import load_config

    cfg = load_config(repo_root / "configs" / "dataset" / "smoke" / "ptbxl_tp_smoke_200.json")
    name = derive_dataset_filename(cfg)
    assert (
        name
        == "ptbxl__turning_points__40hz-original-mgap80ms__500hz__code6strict__bp0p5-40hz-o4__resample-300hz__norm-p95med__natural__leads-0-1-2-3-4-5-6-7-8-9-10-11__limit-200.h5"
    )


def test_turning_points_filename():
    cfg = _cfg(
        node_reduction={
            "method": "turning_points",
            "turning_points": {"cutoff_hz": 40.0, "amplitude_source": "original"},
        }
    )
    name = derive_dataset_filename(cfg)
    assert name == "ptbxl__turning_points__40hz-original__500hz__natural__leads-0-1-11.h5"


def test_turning_points_filtered_filename():
    cfg = _cfg(
        node_reduction={
            "method": "turning_points",
            "turning_points": {"cutoff_hz": 20.0, "amplitude_source": "filtered"},
        }
    )
    name = derive_dataset_filename(cfg)
    assert "20hz-filtered" in name


def test_turning_points_max_gap_in_filename():
    cfg = _cfg(
        node_reduction={
            "method": "turning_points",
            "turning_points": {"cutoff_hz": 40.0, "max_gap_ms": 80.0},
        }
    )
    name = derive_dataset_filename(cfg)
    assert "-mgap80ms__" in name


def test_x_axis_time_graph_token():
    cfg = _cfg(graph={"x_axis": "time"})
    assert "__natural-xtime__" in derive_dataset_filename(cfg)


def test_code6_strict_label_mapping_token_after_variant():
    cfg = _cfg(ptbxl_label_mapping="code6_strict")
    name = derive_dataset_filename(cfg)
    assert "ptbxl__pip_anchored__k30__500hz__code6strict__" in name
