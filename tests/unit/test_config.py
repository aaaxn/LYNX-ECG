from __future__ import annotations

import math
from pathlib import Path

import pytest
from pydantic import ValidationError

from lynx_ecg.config.dataset import load_config
from lynx_ecg.config.training import TrainPreset, load_train_preset

pytestmark = pytest.mark.unit

CONFIGS = Path(__file__).resolve().parents[2] / "configs"
PRESET = {
    "run_name": "r",
    "dataset_path": "x.h5",
    "test_dataset_path": None,
    "split": "split_paper",
    "split_paths": {"split_paper": "split.csv"},
}


@pytest.mark.parametrize("path", sorted(CONFIGS.glob("dataset/*.json")), ids=lambda p: p.stem)
def test_shipped_dataset_configs_load(path: Path) -> None:
    load_config(path)


@pytest.mark.parametrize("path", sorted(CONFIGS.glob("train/*.json")), ids=lambda p: p.stem)
def test_shipped_training_presets_build_a_model(path: Path) -> None:
    preset = load_train_preset(path)
    assert not any(Path(p).is_absolute() for p in (preset.dataset_path, preset.results_dir))
    preset.model.build(num_classes=6, num_leads=12)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"split": "split_patient_free"}, "needs a CSV in split_paths"),
        ({"split": "split_code_v2"}, "split"),
        ({"split_paths": {"split_normal": "split.csv"}}, "split_paths"),
        ({"optim": {"learning_rate": 1}}, "learning_rate"),
        ({"optim": {"grad_clip_norm": 0.0}}, "grad_clip_norm"),
        ({"optim": {"grad_clip_norm": math.nan}}, "grad_clip_norm"),
        ({"optim": {"schedule": "plateau", "warmup_epochs": 1}}, "needs schedule='cosine'"),
        ({"sampling": {"mode": "dynamic_pos_neg"}}, "needs n_neg"),
        ({"sampling": {"n_neg": 10}}, "need mode='dynamic_pos_neg'"),
        ({"sampling": {"cyclic_ipw": True}}, "need mode='dynamic_pos_neg'"),
        ({"augment": {"amplitude_scale": [1.2, 0.8]}}, "0 < low <= high"),
        ({"model": {"axial_heads": 3}}, "must be divisible"),
        ({"model": {"hidden_channels": 12, "beat_encoder": {"heads": 4}}}, "must be even"),
    ],
)
def test_presets_that_cannot_run_are_refused(changes: dict, message: str) -> None:
    TrainPreset.model_validate(PRESET)
    with pytest.raises(ValidationError, match=message):
        TrainPreset.model_validate(PRESET | changes)
