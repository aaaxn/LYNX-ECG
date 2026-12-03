from __future__ import annotations

import json
import warnings
from pathlib import Path

import pytest
from pydantic import ValidationError

from config.models import (
    BuildConfig,
    DatasetConfig,
    GraphConfig,
    NodeReductionConfig,
    QCConfig,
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
            "method": "pip_anchored",
            "pip_anchored": {"target_nodes": 30},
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


def test_resample_to_hz_sets_effective_rate():
    cfg = DatasetConfig.model_validate(_codetest_tp_dict(resample_to_hz=300))
    assert cfg.sampling_rate == 400
    assert cfg.resample_to_hz == 300
    assert cfg.effective_sampling_rate == 300


def test_effective_rate_defaults_to_sampling_rate_without_resample():
    cfg = DatasetConfig.model_validate(_codetest_tp_dict())
    assert cfg.resample_to_hz is None
    assert cfg.effective_sampling_rate == 400


def test_resample_to_same_rate_is_rejected():
    with pytest.raises(ValidationError, match="resample_to_hz"):
        DatasetConfig.model_validate(_codetest_tp_dict(resample_to_hz=400))


def test_cutoff_validated_against_effective_nyquist():
    with pytest.raises(ValidationError, match="Nyquist"):
        DatasetConfig.model_validate(
            _codetest_tp_dict(
                resample_to_hz=60,
                node_reduction={"method": "turning_points", "turning_points": {"cutoff_hz": 40.0}},
            )
        )


def test_signal_filter_rejects_inverted_band():
    with pytest.raises(ValidationError, match="highpass_hz < lowpass_hz"):
        DatasetConfig.model_validate(
            _codetest_tp_dict(signal_filter={"highpass_hz": 40.0, "lowpass_hz": 0.5})
        )


def test_signal_filter_lowpass_validated_against_source_nyquist():
    with pytest.raises(ValidationError, match="Nyquist"):
        DatasetConfig.model_validate(
            _codetest_tp_dict(signal_filter={"highpass_hz": 0.5, "lowpass_hz": 250.0})
        )


def test_minimal_none_validates():
    cfg = DatasetConfig.model_validate(_minimal_dataset_dict(node_reduction={"method": "none"}))
    assert cfg.node_reduction.pip_anchored is None


@pytest.mark.parametrize(
    ("section", "field", "value"),
    [
        ("qc", "partial_beats", "keep_with_flags"),
        ("reporting", "enabled", True),
        ("visualization", "seed", 42),
    ],
)
def test_persisted_contract_fields_stay_accepted(section: str, field: str, value: object) -> None:
    """Every built HDF5 stores these fields in its config_json contract.

    They drive no runtime branch, so they look dead. Removing one makes
    `require_dataset_contract` reject every dataset built before the removal.
    """
    config = DatasetConfig.model_validate(_minimal_dataset_dict(**{section: {field: value}}))
    assert getattr(getattr(config, section), field) == value


def test_pip_anchored_missing_subconfig_fails():
    with pytest.raises(ValidationError):
        DatasetConfig.model_validate(
            _minimal_dataset_dict(node_reduction={"method": "pip_anchored"})
        )


def test_pip_anchored_target_below_anchors_fails():
    with pytest.raises(ValidationError) as exc:
        DatasetConfig.model_validate(
            _minimal_dataset_dict(
                node_reduction={"method": "pip_anchored", "pip_anchored": {"target_nodes": 2}}
            )
        )
    assert "anchors" in str(exc.value).lower()


def test_pip_anchored_target_equals_anchors_passes():
    cfg = DatasetConfig.model_validate(
        _minimal_dataset_dict(
            node_reduction={
                "method": "pip_anchored",
                "pip_anchored": {"target_nodes": 3},
            }
        )
    )
    assert cfg.node_reduction.pip_anchored.target_nodes == 3


def test_wrong_subconfig_for_method_fails():
    with pytest.raises(ValidationError, match="does not accept 'pip_anchored'"):
        DatasetConfig.model_validate(
            _minimal_dataset_dict(
                node_reduction={
                    "method": "turning_points",
                    "turning_points": {},
                    "pip_anchored": {"target_nodes": 30},
                }
            )
        )


def test_none_with_subconfig_warns():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        NodeReductionConfig.model_validate({"method": "none", "pip_anchored": {"target_nodes": 30}})
    assert any("ignored" in str(w.message) for w in caught)


def test_turning_points_cutoff_above_nyquist_fails():
    with pytest.raises(ValidationError) as exc:
        DatasetConfig.model_validate(
            _minimal_dataset_dict(
                sampling_rate=100,
                source_variant="100hz",
                node_reduction={
                    "method": "turning_points",
                    "turning_points": {"cutoff_hz": 50.0},
                },
            )
        )
    assert "nyquist" in str(exc.value).lower()


def test_temporal_edges_nonempty_rejected():
    for value in ([1], [-2], [0, 2], [2]):
        with pytest.raises(ValidationError) as exc:
            GraphConfig.model_validate({"temporal_edges": value})
        assert "temporal_edges" in str(exc.value)


def test_include_edge_type_true_rejected():
    with pytest.raises(ValidationError) as exc:
        GraphConfig.model_validate({"include_edge_type": True})
    assert "include_edge_type" in str(exc.value)
    with pytest.raises(ValidationError):
        GraphConfig.model_validate({"include_edge_type": True, "temporal_edges": [2]})


def test_qc_rpeak_hr_range_inverted_fails():
    with pytest.raises(ValidationError):
        QCConfig.model_validate({"rpeak_hr_range_bpm": [240, 30]})


def test_qc_beat_rr_range_inverted_fails():
    with pytest.raises(ValidationError):
        QCConfig.model_validate({"beat_rr_range_seconds": [2.0, 0.25]})


def test_build_jobs_zero_fails():
    with pytest.raises(ValidationError):
        BuildConfig.model_validate({"jobs": 0})


def test_build_jobs_minus_one_passes():
    cfg = BuildConfig.model_validate({"jobs": -1})
    assert cfg.jobs == -1


def test_build_jobs_minus_two_fails():
    with pytest.raises(ValidationError):
        BuildConfig.model_validate({"jobs": -2})


def test_unknown_source_variant_fails():
    bad = _minimal_dataset_dict(source_variant="999hz")
    with pytest.raises(ValidationError) as exc:
        DatasetConfig.model_validate(bad)
    assert "source_variant" in str(exc.value).lower()


def test_sampling_rate_mismatch_fails():
    bad = _minimal_dataset_dict(source_variant="100hz", sampling_rate=500)
    with pytest.raises(ValidationError) as exc:
        DatasetConfig.model_validate(bad)
    assert "sampling_rate" in str(exc.value).lower()


def test_code15_filtered_400hz_validates():
    cfg = DatasetConfig.model_validate(
        _minimal_dataset_dict(
            dataset_source="code15", source_variant="filtered_400hz", sampling_rate=400
        )
    )
    assert cfg.dataset_source == "code15"


def test_graph_leads_empty_fails():
    bad = _minimal_dataset_dict(graph_leads=[])
    with pytest.raises(ValidationError):
        DatasetConfig.model_validate(bad)


def test_graph_leads_negative_fails():
    bad = _minimal_dataset_dict(graph_leads=[-1, 0])
    with pytest.raises(ValidationError):
        DatasetConfig.model_validate(bad)


def test_graph_leads_duplicates_fails():
    bad = _minimal_dataset_dict(graph_leads=[1, 1, 2])
    with pytest.raises(ValidationError):
        DatasetConfig.model_validate(bad)


def test_node_features_without_amplitude_fails():
    bad = _minimal_dataset_dict(node_features=["t_norm_beat"])
    with pytest.raises(ValidationError):
        DatasetConfig.model_validate(bad)


def test_node_features_amplitude_not_first_fails():
    bad = _minimal_dataset_dict(node_features=["t_norm_beat", "amplitude"])
    with pytest.raises(ValidationError):
        DatasetConfig.model_validate(bad)


def test_node_features_only_amplitude_passes():
    cfg = DatasetConfig.model_validate(_minimal_dataset_dict(node_features=["amplitude"]))
    assert cfg.node_features == ["amplitude"]


def test_limit_exams_zero_fails():
    bad = _minimal_dataset_dict(limit_exams=0)
    with pytest.raises(ValidationError):
        DatasetConfig.model_validate(bad)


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
        ("split_paper", {}),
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
