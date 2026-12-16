from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
from pydantic import ValidationError

from config.models import DatasetConfig, load_config
from config.train_models import OptimConfig, SamplingConfig, TrainPreset, load_train_preset

pytestmark = pytest.mark.unit


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def test_persisted_contract_fields_and_legacy_normalization() -> None:
    payload = {
        "dataset_source": "ptbxl",
        "source_variant": "500hz",
        "sampling_rate": 500,
        "graph_leads": [1],
        "qc": {"partial_beats": "keep_with_flags"},
        "reporting": {"enabled": True},
        "visualization": {"seed": 42},
        "node_reduction": {
            "method": "vw_pip",
            "vw_pip": {"target_nodes": 20, "pip_steps": 3, "metric": "l2"},
            "uniform": None,
            "turning_points": None,
        },
    }
    cfg = DatasetConfig.model_validate(payload)
    assert cfg.node_reduction.vw_pip.target_nodes == 20
    assert cfg.graph.storage == "compact_nodes_v2"


SHIPPED_PRESETS = [
    (path.parent.name, path.stem)
    for path in sorted((_repo_root() / "configs" / "dataset").rglob("*.json"))
]


@pytest.mark.parametrize("subdir,preset", SHIPPED_PRESETS)
def test_shipped_preset_validates(subdir: str, preset: str) -> None:
    path = _repo_root() / "configs" / "dataset" / subdir / f"{preset}.json"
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


def test_optim_and_sampling_config_validation() -> None:
    for bad in (0.0, math.nan):
        with pytest.raises(ValidationError, match="grad_clip_norm"):
            OptimConfig(grad_clip_norm=bad)
    with pytest.raises(ValidationError, match="n_neg"):
        SamplingConfig.model_validate({"mode": "dynamic_pos_neg"})
    with pytest.raises(ValidationError, match="n_neg"):
        SamplingConfig.model_validate({"mode": "natural", "n_neg": 1000})
