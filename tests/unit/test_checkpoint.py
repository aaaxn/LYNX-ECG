from __future__ import annotations

import numpy as np
import pytest
import torch
from torch.optim.lr_scheduler import ReduceLROnPlateau

from config.train_models import SubgraphRepresentationConfig
from ecg_checkpoint_io import CheckpointFormatError, map_tensor_leaves
from models.hier_model import LynxECGModel
from tests.unit.fixtures import OTHER_FILE_SPLIT_RECORD, MinimalModel
from training.checkpoint import (
    load_checkpoint,
    load_model_state,
    reconstruct_model_from_ckpt,
    require_checkpoint_thresholds,
    resolve_split_record,
    save_checkpoint,
)
from training.hdf5_meta import DatasetFingerprint
from training.splits import SplitRecord, exam_ids_sha256

pytestmark = [pytest.mark.unit]

_FINGERPRINT = DatasetFingerprint(
    num_classes=3,
    num_leads=2,
    class_names=["A", "B", "C"],
    sampling_rate=500,
    node_feature_names=["amplitude", "t_norm_beat"],
    edge_attr_names=["delta_t", "delta_y"],
    amplitude_normalization=None,
    graph_type="natural",
    graph_x_axis="index",
    node_reduction={
        "method": "uniform",
        "target_nodes": 30,
    },
)


def _tiny_model(beat_encoder: str = "gine") -> LynxECGModel:
    return LynxECGModel(
        num_classes=3,
        num_leads=2,
        in_channels=2,
        edge_dim=2,
        hidden_channels=16,
        beat_encoder=beat_encoder,
        beat_encoder_layers=2,
        beat_encoder_mlp_hidden=24,
        dropout=0.2,
        axial_layers=1,
        axial_lead_layers=1,
        axial_heads=2,
    )


def _save(
    tmp_path,
    model,
    *,
    epoch: int = 7,
    symmetrize_edges: bool = False,
    subgraph_representation=None,
    split_record=OTHER_FILE_SPLIT_RECORD,
):
    optimizer = torch.optim.AdamW(model.parameters())
    scheduler = ReduceLROnPlateau(optimizer, mode="max")
    path = tmp_path / "ckpt.pt"
    save_checkpoint(
        path,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        epoch=epoch,
        metric_dict={"f1/macro": 0.5},
        thresholds=np.array([0.1, 0.2, 0.3]),
        class_names=["A", "B", "C"],
        dataset_fingerprint=_FINGERPRINT,
        symmetrize_edges=symmetrize_edges,
        subgraph_representation=(
            subgraph_representation
            if subgraph_representation is not None
            else SubgraphRepresentationConfig()
        ),
        split_record=split_record,
    )
    return path


def test_reconstruct_round_trips_architecture_and_weights(tmp_path):
    torch.manual_seed(0)
    model = _tiny_model()
    path = _save(tmp_path, model)

    rebuilt, state = reconstruct_model_from_ckpt(path)

    assert rebuilt.hparams == model.hparams
    original_sd = model.state_dict()
    rebuilt_sd = rebuilt.state_dict()
    assert original_sd.keys() == rebuilt_sd.keys()
    for key, tensor in original_sd.items():
        assert torch.equal(tensor, rebuilt_sd[key]), key
    assert state["epoch"] == 7
    assert state["class_names"] == ["A", "B", "C"]
    np.testing.assert_array_equal(state["thresholds"], np.array([0.1, 0.2, 0.3]))
    assert state["dataset_fingerprint"] == {
        "num_classes": 3,
        "num_leads": 2,
        "class_names": ["A", "B", "C"],
        "sampling_rate": 500,
        "node_feature_names": ["amplitude", "t_norm_beat"],
        "edge_attr_names": ["delta_t", "delta_y"],
        "amplitude_normalization": None,
        "graph_type": "natural",
        "graph_x_axis": "index",
        "node_reduction": {
            "method": "uniform",
            "target_nodes": 30,
        },
    }
    assert state["symmetrize_edges"] is False


@pytest.mark.parametrize("beat_encoder", ["gine", "graph_gps"])
def test_checkpoint_round_trips_each_beat_encoder(tmp_path, beat_encoder):
    model = _tiny_model(beat_encoder)
    path = _save(tmp_path, model)

    rebuilt, state = reconstruct_model_from_ckpt(path)

    assert rebuilt.hparams == model.hparams
    assert state["model_hparams"]["beat_encoder"] == beat_encoder
    for key, tensor in model.state_dict().items():
        assert torch.equal(tensor, rebuilt.state_dict()[key]), key


def test_historical_within_lead_checkpoint_preserves_predictions(tmp_path):
    from tests.fixtures.hier_graph import single_exam_ring_inputs

    model = _tiny_model().eval()
    path = _save(tmp_path, model)
    state = load_checkpoint(path)
    state["model_hparams"]["cross_lead_mode"] = "none"
    state["model_hparams"]["cross_lead_scorer_config"] = None
    state["model_hparams"]["phase2"] = "axial"
    state["model_hparams"]["pooling"] = "class_queries"
    state["model_hparams"]["gatv2_heads"] = 4
    state["model_hparams"]["gatv2_layers"] = 2
    state["model_hparams"]["gatv2_max_edge_step"] = 1
    state["model_hparams"]["gatv2_edge_step_mode"] = "signed"
    torch.save(state, path)

    rebuilt, _ = reconstruct_model_from_ckpt(path)
    rebuilt.eval()
    batch = single_exam_ring_inputs()
    expected = model(**batch, return_attention=True)
    actual = rebuilt(**batch, return_attention=True)
    assert torch.equal(actual.logits, expected.logits)
    assert actual.attention is not None and expected.attention is not None
    assert torch.equal(actual.attention.inter_lead, expected.attention.inter_lead)
    assert rebuilt.state_dict().keys() == model.state_dict().keys()
    for key, tensor in model.state_dict().items():
        assert torch.equal(tensor, rebuilt.state_dict()[key]), key


@pytest.mark.parametrize(
    ("mode", "scorer_config"),
    [
        ("lds", {"pairing": "all"}),
        ("fixed", None),
        ("none", {}),
    ],
)
def test_checkpoint_rejects_removed_cross_lead_architecture(tmp_path, mode, scorer_config):
    model = _tiny_model()
    path = _save(tmp_path, model)
    state = load_checkpoint(path)
    state["model_hparams"]["cross_lead_mode"] = mode
    state["model_hparams"]["cross_lead_scorer_config"] = scorer_config
    torch.save(state, path)

    with pytest.raises(ValueError, match="unsupported cross-lead architecture"):
        reconstruct_model_from_ckpt(path)
    with pytest.raises(ValueError, match="unsupported cross-lead architecture"):
        load_model_state(model, state)
    assert state["model_hparams"]["cross_lead_mode"] == mode
    assert state["model_hparams"]["cross_lead_scorer_config"] == scorer_config


def test_checkpoint_rejects_removed_lynx_v1_gatv2_phase2(tmp_path):
    path = _save(tmp_path, _tiny_model())
    state = load_checkpoint(path)
    state["model_hparams"]["phase2"] = "gatv2"
    torch.save(state, path)

    with pytest.raises(ValueError, match="archive/lynx-v1"):
        reconstruct_model_from_ckpt(path)


@pytest.mark.parametrize(
    "invalid",
    [
        0,
        1,
        "false",
    ],
)
def test_checkpoint_rejects_non_boolean_symmetrize_edges(tmp_path, invalid):
    path = _save(tmp_path, _tiny_model())
    state = load_checkpoint(path)
    state["symmetrize_edges"] = invalid
    torch.save(state, path)

    with pytest.raises(ValueError, match="symmetrize_edges"):
        load_checkpoint(path)


def test_symmetrize_edges_resolver_rejects_missing_field():
    from training.checkpoint import resolve_symmetrize_edges

    with pytest.raises(ValueError, match="no 'symmetrize_edges' field"):
        resolve_symmetrize_edges({})
    assert resolve_symmetrize_edges({"symmetrize_edges": True}) is True


def test_checkpoint_representation_resolver_rejects_missing_payload():
    from training.checkpoint import resolve_subgraph_representation

    with pytest.raises(ValueError, match="no 'subgraph_representation' payload"):
        resolve_subgraph_representation({})


@pytest.mark.parametrize(
    "payload",
    [
        pytest.param(
            {"adjacency": "stored_visibility"},
            id="missing-edge-attributes",
        ),
        pytest.param(
            {"edge_attributes": "derived"},
            id="missing-adjacency",
        ),
        pytest.param(
            {
                "adjacency": "stored_visibility",
                "edge_attributes": "derived",
                "unexpected": True,
            },
            id="extra-key",
        ),
        pytest.param([], id="wrong-mapping-type"),
        pytest.param(
            {"adjacency": "knn", "edge_attributes": "derived"},
            id="invalid-adjacency",
        ),
        pytest.param(
            {"adjacency": "stored_visibility", "edge_attributes": "learned"},
            id="invalid-edge-attributes",
        ),
    ],
)
def test_checkpoint_representation_resolver_rejects_malformed_present_payload(
    payload,
):
    from training.checkpoint import resolve_subgraph_representation

    with pytest.raises(ValueError, match="subgraph_representation"):
        resolve_subgraph_representation({"subgraph_representation": payload})


def test_checkpoint_load_seam_rejects_incomplete_present_representation(tmp_path):
    path = tmp_path / "malformed.pt"
    torch.save({"symmetrize_edges": False, "subgraph_representation": {}}, path)

    with pytest.raises(ValueError, match="subgraph_representation"):
        load_checkpoint(path)


def test_hparams_capture_matches_constructor_signature():
    import inspect

    params = [p for p in inspect.signature(LynxECGModel.__init__).parameters if p != "self"]
    model = _tiny_model()
    assert sorted(model.hparams.keys()) == sorted(params)


def test_save_checkpoint_from_compiled_model_has_clean_keys(tmp_path):
    model = _tiny_model()
    path = _save(tmp_path, torch.compile(model))
    state = load_checkpoint(path)
    assert all(not k.startswith("_orig_mod.") for k in state["model_state"])
    rebuilt, _ = reconstruct_model_from_ckpt(path)
    for key, value in rebuilt.state_dict().items():
        torch.testing.assert_close(value, model.state_dict()[key])


def test_save_checkpoint_atomically_overwrites_with_new_epoch(tmp_path):
    model = _tiny_model()
    path = _save(tmp_path, model, epoch=7)
    assert load_checkpoint(path)["epoch"] == 7

    _save(tmp_path, model, epoch=8)

    assert load_checkpoint(path)["epoch"] == 8
    assert list(tmp_path.glob(f".{path.name}.*.tmp")) == []


def test_save_checkpoint_serializer_failure_preserves_old_checkpoint(tmp_path, monkeypatch):
    model = _tiny_model()
    path = _save(tmp_path, model, epoch=7)

    def fail_after_partial_write(state, staged_path) -> None:
        staged_path.write_bytes(b"partial checkpoint")
        raise RuntimeError("serialization failed")

    with monkeypatch.context() as patch:
        patch.setattr(torch, "save", fail_after_partial_write)
        with pytest.raises(RuntimeError, match="serialization failed"):
            _save(tmp_path, model, epoch=8)

    assert load_checkpoint(path)["epoch"] == 7
    assert list(tmp_path.glob(f".{path.name}.*.tmp")) == []


def test_save_checkpoint_loader_rejection_preserves_old_checkpoint(tmp_path, monkeypatch):
    import training.checkpoint as checkpoint_module

    model = _tiny_model()
    path = _save(tmp_path, model, epoch=7)

    def reject_staged_checkpoint(staged_path):
        assert staged_path != path
        assert staged_path.parent == path.parent
        raise ValueError("staged checkpoint rejected")

    with monkeypatch.context() as patch:
        patch.setattr(checkpoint_module, "load_checkpoint", reject_staged_checkpoint)
        with pytest.raises(ValueError, match="staged checkpoint rejected"):
            _save(tmp_path, model, epoch=8)

    assert load_checkpoint(path)["epoch"] == 7
    assert list(tmp_path.glob(f".{path.name}.*.tmp")) == []


def _assert_optimizer_state_equal(loaded, expected):
    assert loaded["param_groups"] == expected["param_groups"]
    assert loaded["state"].keys() == expected["state"].keys()
    for param_id, sub in expected["state"].items():
        assert loaded["state"][param_id].keys() == sub.keys()
        for key, value in sub.items():
            other = loaded["state"][param_id][key]
            if torch.is_tensor(value):
                assert torch.equal(value.cpu(), other)
            else:
                assert value == other


def test_require_checkpoint_thresholds_returns_validated_float64_array():
    thresholds = torch.tensor([0.1, 0.5, 1.0], dtype=torch.float32)

    result = require_checkpoint_thresholds({"thresholds": thresholds}, num_classes=3)

    assert result.dtype == np.float64
    np.testing.assert_allclose(result, np.array([0.1, 0.5, 1.0]), rtol=0.0, atol=1e-7)


@pytest.mark.parametrize(
    ("thresholds", "message"),
    [
        (None, "has no per-class thresholds"),
        (torch.tensor(0.5), "rank-1"),
        (torch.tensor([0.2]), "2 classes"),
        (torch.tensor([0.2, float("nan")]), "finite"),
        (torch.tensor([-0.01, 0.5]), r"in \[0, 1\]"),
        (torch.tensor([0.5, 1.01]), r"in \[0, 1\]"),
    ],
)
def test_require_checkpoint_thresholds_rejects_invalid_values(thresholds, message):
    state = {} if thresholds is None else {"thresholds": thresholds}

    with pytest.raises(ValueError, match=message):
        require_checkpoint_thresholds(state, num_classes=2)


def test_full_optimizer_scheduler_metrics_round_trip(tmp_path):
    torch.manual_seed(0)
    model = _tiny_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scheduler = ReduceLROnPlateau(optimizer, mode="max")
    for parameter in model.parameters():
        parameter.grad = torch.randn_like(parameter)
    optimizer.step()
    scheduler.step(0.73)

    metrics = {"f1/macro": 0.42, "auroc/macro": float("nan")}
    representation = SubgraphRepresentationConfig(
        adjacency="temporal_chain", edge_attributes="zero"
    )
    path = tmp_path / "ckpt.pt"
    save_checkpoint(
        path,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        epoch=9,
        metric_dict=metrics,
        thresholds=np.array([0.2, 0.3, 0.4]),
        class_names=["A", "B", "C"],
        dataset_fingerprint=_FINGERPRINT,
        symmetrize_edges=True,
        subgraph_representation=representation,
        split_record=OTHER_FILE_SPLIT_RECORD,
    )

    rebuilt, state = reconstruct_model_from_ckpt(path)
    assert rebuilt.hparams == model.hparams
    for key, tensor in model.state_dict().items():
        assert torch.equal(tensor, rebuilt.state_dict()[key]), key
    assert state["epoch"] == 9
    assert state["metrics"]["f1/macro"] == 0.42
    assert np.isnan(state["metrics"]["auroc/macro"])
    assert state["symmetrize_edges"] is True
    assert state["subgraph_representation"] == representation.model_dump()
    _assert_optimizer_state_equal(state["optimizer_state"], optimizer.state_dict())
    assert state["scheduler_state"] == scheduler.state_dict()


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_save_checkpoint_canonicalizes_cuda_state_to_cpu(tmp_path):
    model = _tiny_model().cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scheduler = ReduceLROnPlateau(optimizer, mode="max")
    for parameter in model.parameters():
        parameter.grad = torch.randn_like(parameter)
    optimizer.step()

    path = tmp_path / "cuda-ckpt.pt"
    save_checkpoint(
        path,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        epoch=1,
        metric_dict={"f1/macro": 0.5},
        thresholds=np.array([0.2, 0.3, 0.4]),
        class_names=["A", "B", "C"],
        dataset_fingerprint=_FINGERPRINT,
        symmetrize_edges=False,
        subgraph_representation=SubgraphRepresentationConfig(),
        split_record=OTHER_FILE_SPLIT_RECORD,
    )

    state = load_checkpoint(path)
    devices: list[str] = []
    map_tensor_leaves(state, lambda tensor: devices.append(tensor.device.type))
    assert devices
    assert set(devices) == {"cpu"}
    _assert_optimizer_state_equal(state["optimizer_state"], optimizer.state_dict())


def test_shared_loader_rejects_numpy_payload_without_fallback(tmp_path):
    path = tmp_path / "legacy.pt"
    torch.save(
        {
            "model_state": {"weight": torch.zeros(2)},
            "thresholds": np.array([0.1, 0.2, 0.3]),
            "epoch": 1,
        },
        path,
    )
    with pytest.raises(CheckpointFormatError, match="unsafe fallback"):
        load_checkpoint(path)


@pytest.mark.parametrize("metric_value", [np.float64(0.5)], ids=["np-scalar"])
def test_save_checkpoint_rejects_unsupported_object_before_write(tmp_path, metric_value):
    model = _tiny_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scheduler = ReduceLROnPlateau(optimizer, mode="max")
    with pytest.raises(CheckpointFormatError, match="unsupported checkpoint object"):
        save_checkpoint(
            tmp_path / "ckpt.pt",
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            epoch=1,
            metric_dict={"f1/macro": 0.5, "extra": metric_value},
            thresholds=np.array([0.2, 0.3, 0.4]),
            class_names=["A", "B", "C"],
            dataset_fingerprint=_FINGERPRINT,
            symmetrize_edges=False,
            subgraph_representation=SubgraphRepresentationConfig(),
            split_record=OTHER_FILE_SPLIT_RECORD,
        )
    assert list(tmp_path.iterdir()) == []


def test_split_record_survives_save_and_load(tmp_path):
    record = SplitRecord(
        name="split_normal",
        sorted_exam_ids_sha256=exam_ids_sha256(np.array(["a", "b", "c", "d", "e"])),
        part=np.array([1, 3, 2, 0, 1], dtype=np.uint8),
    )
    path = _save(tmp_path, MinimalModel(), split_record=record)

    loaded = resolve_split_record(load_checkpoint(path))

    assert loaded is not None
    assert loaded.name == record.name
    assert loaded.sorted_exam_ids_sha256 == record.sorted_exam_ids_sha256
    assert loaded.part.dtype == np.uint8
    assert loaded.part.tolist() == record.part.tolist()


def _split_payload(**changes):
    payload = {
        "name": "split_paper",
        "sorted_exam_ids_sha256": "0" * 64,
        "part": torch.tensor([0, 1, 2, 3], dtype=torch.uint8),
    }
    payload.update(changes)
    return payload


@pytest.mark.parametrize(
    "payload",
    [
        ["split_paper"],
        _split_payload(name="split_code_v2"),
        _split_payload(sorted_exam_ids_sha256="0" * 63),
        _split_payload(sorted_exam_ids_sha256="G" * 64),
        _split_payload(part=torch.tensor([0, 1], dtype=torch.int64)),
        _split_payload(part=torch.zeros((2, 2), dtype=torch.uint8)),
        _split_payload(part=torch.tensor([0, 4], dtype=torch.uint8)),
        _split_payload(seed=0),
        {"name": "split_paper", "part": torch.zeros(2, dtype=torch.uint8)},
    ],
)
def test_malformed_split_record_is_rejected(tmp_path, payload):
    path = tmp_path / "ckpt.pt"
    torch.save(
        {
            "split": payload,
            "symmetrize_edges": False,
            "subgraph_representation": SubgraphRepresentationConfig().model_dump(),
        },
        path,
    )
    with pytest.raises(ValueError, match="'split' payload is malformed"):
        load_checkpoint(path)


def test_lynx_v1_gatv2_checkpoint_reports_archive_branch():
    from training.checkpoint import resolve_model_hparams

    legacy = {
        "num_classes": 6,
        "num_leads": 12,
        "in_channels": 2,
        "edge_dim": 2,
        "hidden_channels": 128,
        "beat_encoder": "gine",
        "gatv2_heads": 4,
        "gatv2_layers": 2,
    }
    with pytest.raises(ValueError, match="archive/lynx-v1"):
        resolve_model_hparams(legacy)


def test_lynx_model_preserves_saved_checkpoint_state_dict_prefixes():
    keys = set(_tiny_model().state_dict().keys())
    for prefix in ("subgraph_encoder.", "regional_readout.", "axial.", "class_query_pool."):
        assert any(k.startswith(prefix) for k in keys), f"missing state_dict prefix {prefix!r}"
