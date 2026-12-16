from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from config.models import (
    DatasetConfig,
    load_config,
)
from config.train_models import TrainPreset, load_train_preset

pytestmark = pytest.mark.unit


def _minimal_dataset_dict(**overrides):
    base = {
        "dataset_source": "ptbxl",
        "source_variant": "500hz",
        "sampling_rate": 500,
        "graph_leads": [1],
        "node_reduction": {
            "method": "uniform",
            "uniform": {"target_nodes": 30},
        },
    }
    base.update(overrides)
    return base


def _codetest_tp_dict(**overrides):
    base = {
        "dataset_source": "codetest",
        "source_variant": "raw_400hz",
        "sampling_rate": 400,
        "graph_leads": [0, 1],
        "node_reduction": {
            "method": "turning_points",
            "turning_points": {"cutoff_hz": 40.0},
        },
    }
    base.update(overrides)
    return base


@pytest.mark.parametrize(
    ("section", "field", "value"),
    [
        ("qc", "partial_beats", "keep_with_flags"),
        ("reporting", "enabled", True),
        ("visualization", "seed", 42),
    ],
)
def test_persisted_contract_fields_stay_accepted(section: str, field: str, value: object) -> None:
    config = DatasetConfig.model_validate(_minimal_dataset_dict(**{section: {field: value}}))
    assert getattr(getattr(config, section), field) == value


def test_persisted_null_reducer_subconfigs_stay_accepted() -> None:
    reduction = {
        "method": "uniform",
        "pip_anchored": None,
        "uniform": {"target_nodes": 30},
        "median_pool": None,
        "turning_points": None,
    }
    config = DatasetConfig.model_validate(_minimal_dataset_dict(node_reduction=reduction))
    assert json.loads(config.model_dump_json())["node_reduction"] == reduction


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


SHIPPED_PRESETS = [
    (path.parent.name, path.stem)
    for path in sorted(
        (Path(__file__).resolve().parents[2] / "configs" / "dataset").rglob("*.json")
    )
]


@pytest.mark.parametrize("subdir,preset", SHIPPED_PRESETS)
def test_shipped_preset_validates(subdir: str, preset: str) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    path = repo_root / "configs" / "dataset" / subdir / f"{preset}.json"
    assert path.exists(), f"missing preset: {path}"
    load_config(path)
    assert "config_schema_version" not in json.loads(path.read_text())


TRAIN_PRESET_PATHS = sorted((_repo_root() / "configs" / "train").rglob("*.json"))


@pytest.mark.parametrize("path", TRAIN_PRESET_PATHS, ids=lambda p: str(p.relative_to(_repo_root())))
def test_shipped_train_preset_validates(path: Path) -> None:
    cfg = load_train_preset(path)
    assert cfg.results_dir == "results"
    assert not Path(cfg.dataset_path).is_absolute()
    assert cfg.test_dataset_path is None or not Path(cfg.test_dataset_path).is_absolute()


@pytest.mark.parametrize(
    ("split", "split_paths"),
    [
        ("split_patient_free", {"split_paper": "splits/code100.csv"}),
        ("split_code_v2", {"split_paper": "splits/code100.csv"}),
        ("split_normal", {"split_normal": "splits/code100.csv"}),
        (None, {"split_paper": "splits/code100.csv"}),
    ],
)
def test_train_preset_rejects_a_split_it_cannot_resolve(split, split_paths) -> None:
    payload = {
        "run_name": "r",
        "dataset_path": "graph_datasets/x.h5",
        "test_dataset_path": None,
        "split_paths": split_paths,
    }
    if split is not None:
        payload["split"] = split
    with pytest.raises(ValidationError):
        TrainPreset.model_validate(payload)
