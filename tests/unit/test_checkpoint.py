from __future__ import annotations

import inspect

import numpy as np
import pytest
import torch
from torch.optim.lr_scheduler import ReduceLROnPlateau

from config.train_models import SubgraphRepresentationConfig
from ecg_checkpoint_io import CheckpointFormatError, map_tensor_leaves
from models.hier_model import LynxECGModel
from tests.fixtures.hier_graph import single_exam_ring_inputs
from tests.unit.fixtures import OTHER_FILE_SPLIT_RECORD, MinimalModel
from training.checkpoint import (
    load_checkpoint,
    load_model_state,
    reconstruct_model_from_ckpt,
    require_checkpoint_thresholds,
    resolve_model_hparams,
    resolve_split_record,
    resolve_subgraph_representation,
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
    amplitude_normalization="p95_lead_median",
    graph_type="natural",
    graph_x_axis="time_int",
    node_reduction={"method": "vw_pip", "target_nodes": 20, "pip_steps": 3, "metric": "l2"},
    compact_v2_spec={
        "storage_format": "compact_nodes_v2",
        "amplitude_quant_scale": 256,
        "post_r_fraction": 0.5,
    },
)


def _tiny_model() -> LynxECGModel:
    return LynxECGModel(
        num_classes=3,
        num_leads=2,
        in_channels=2,
        edge_dim=2,
        hidden_channels=16,
        beat_encoder_layers=2,
        beat_encoder_mlp_hidden=24,
        beat_encoder_heads=2,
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
    subgraph_representation: SubgraphRepresentationConfig | None = None,
    split_record: SplitRecord | None = OTHER_FILE_SPLIT_RECORD,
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
        subgraph_representation=subgraph_representation or SubgraphRepresentationConfig(),
        split_record=split_record,
    )
    return path


def _assert_optimizer_state_equal(loaded, expected) -> None:
    assert loaded["param_groups"] == expected["param_groups"]
    assert loaded["state"].keys() == expected["state"].keys()
    for param_id, sub in expected["state"].items():
        for key, value in sub.items():
            other = loaded["state"][param_id][key]
            assert torch.equal(value.cpu(), other) if torch.is_tensor(value) else value == other


def test_reconstruct_round_trips_architecture_weights_and_optimizer(tmp_path) -> None:
    torch.manual_seed(0)
    model = _tiny_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scheduler = ReduceLROnPlateau(optimizer, mode="max")
    for p in model.parameters():
        p.grad = torch.randn_like(p)
    optimizer.step()
    scheduler.step(0.73)

    rep = SubgraphRepresentationConfig(adjacency="temporal_chain", edge_attributes="zero")
    path = tmp_path / "ckpt.pt"
    save_checkpoint(
        path,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        epoch=9,
        metric_dict={"f1/macro": 0.42, "auroc/macro": float("nan")},
        thresholds=np.array([0.2, 0.3, 0.4]),
        class_names=["A", "B", "C"],
        dataset_fingerprint=_FINGERPRINT,
        subgraph_representation=rep,
        split_record=OTHER_FILE_SPLIT_RECORD,
    )

    rebuilt, state = reconstruct_model_from_ckpt(path)
    assert rebuilt.hparams == model.hparams
    for key, tensor in model.state_dict().items():
        assert torch.equal(tensor, rebuilt.state_dict()[key]), key
    assert state["epoch"] == 9 and state["class_names"] == ["A", "B", "C"]
    assert state["metrics"]["f1/macro"] == 0.42 and np.isnan(state["metrics"]["auroc/macro"])
    assert state["subgraph_representation"] == rep.model_dump()
    assert "symmetrize_edges" not in state
    _assert_optimizer_state_equal(state["optimizer_state"], optimizer.state_dict())
    assert state["scheduler_state"] == scheduler.state_dict()

    params = [p for p in inspect.signature(LynxECGModel.__init__).parameters if p != "self"]
    assert sorted(model.hparams.keys()) == sorted(params)
    for prefix in ("subgraph_encoder.", "regional_readout.", "axial.", "class_query_pool."):
        assert any(k.startswith(prefix) for k in model.state_dict())

    mapped = map_tensor_leaves(
        {"w": torch.ones(2), "h": [torch.tensor([1.0]), (torch.tensor([2.0]), "s")], "e": 3},
        lambda t: t + 1,
    )
    assert torch.equal(mapped["w"], torch.full((2,), 2.0)) and torch.equal(
        mapped["h"][1][0], torch.tensor([3.0])
    )

    ax_model = LynxECGModel(
        num_classes=3,
        num_leads=2,
        hidden_channels=16,
        beat_encoder_layers=1,
        beat_encoder_heads=2,
        dropout=0.3,
        axial_dropout=0.0,
    )
    assert {
        (layer.dropout_p, layer.dropout.p)
        for layer in [*ax_model.axial.beat_layers, *ax_model.axial.lead_layers]
    } == {(0.0, 0.0)}
    assert ax_model.subgraph_encoder.gps_layers[0].dropout.p == 0.3
    rebuilt_ax, ax_state = reconstruct_model_from_ckpt(_save(tmp_path, ax_model))
    assert (
        ax_state["model_hparams"]["axial_dropout"] == 0.0 and rebuilt_ax.hparams == ax_model.hparams
    )


def test_pre_refactor_v3_checkpoint_loads_and_preserves_predictions(tmp_path) -> None:
    model = _tiny_model().eval()
    path = _save(tmp_path, model)
    state = load_checkpoint(path)
    state["model_hparams"].update(
        {
            "beat_encoder": "graph_gps",
            "node_rpeak_time": True,
            "node_geom_features": True,
            "phase1_readout": "regional_v2",
            "global_rhythm_features": True,
            "beat_timing": True,
            "phase2": "axial",
            "pooling": "class_queries",
        }
    )
    state["model_hparams"].pop("beat_encoder_layerscale_init", None)
    state["model_hparams"].pop("beat_encoder_ffn_mult", None)
    state["symmetrize_edges"] = False
    torch.save(state, path)

    rebuilt, loaded_state = reconstruct_model_from_ckpt(path)
    rebuilt.eval()
    batch = single_exam_ring_inputs()
    torch.testing.assert_close(rebuilt(**batch).logits, model(**batch).logits)
    from training.checkpoint import validate_resume_checkpoint

    assert (
        validate_resume_checkpoint(
            loaded_state,
            target_epochs=10,
            subgraph_representation=SubgraphRepresentationConfig(),
            split_record=OTHER_FILE_SPLIT_RECORD,
            expected_hparams=model.hparams,
        )
        == 7
    )


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"phase2": "gatv2"}, "archive/lynx-v1"),
        ({"pooling": "attn"}, "archive/lynx-v1"),
        ({"beat_encoder": "gine"}, "archive/lynx-v2"),
        ({"phase1_readout": "mean"}, "archive/lynx-v2"),
        ({"global_rhythm_features": False}, "archive/lynx-v2"),
        ({"cross_lead_mode": "lds"}, "unsupported cross-lead"),
    ],
)
def test_checkpoint_rejects_legacy_v1_v2_and_cross_lead_hparams(tmp_path, overrides, match) -> None:
    base = _tiny_model().hparams
    with pytest.raises(ValueError, match=match):
        resolve_model_hparams({**base, **overrides})
    path = _save(tmp_path, _tiny_model())
    state = load_checkpoint(path)
    state["model_hparams"].update(overrides)
    torch.save(state, path)
    with pytest.raises(ValueError, match=match):
        load_model_state(_tiny_model(), state)


def test_checkpoint_rejects_symmetrize_edges_true_and_malformed_representation(tmp_path) -> None:
    path = _save(tmp_path, _tiny_model())
    state = load_checkpoint(path)
    state["symmetrize_edges"] = True
    torch.save(state, path)
    with pytest.raises(ValueError, match="symmetrize_edges"):
        load_checkpoint(path)

    with pytest.raises(ValueError, match="subgraph_representation"):
        resolve_subgraph_representation({})
    for bad in (
        {"adjacency": "dual_visibility"},
        {"adjacency": "knn", "edge_attributes": "derived"},
        [],
    ):
        with pytest.raises(ValueError, match="subgraph_representation"):
            resolve_subgraph_representation({"subgraph_representation": bad})
    with pytest.raises(ValueError, match="archive/lynx-v1"):
        resolve_subgraph_representation(
            {
                "subgraph_representation": {
                    "adjacency": "stored_visibility",
                    "edge_attributes": "derived",
                    "node_rpeak_time": False,
                }
            }
        )
    assert (
        resolve_subgraph_representation(
            {
                "subgraph_representation": {
                    "adjacency": "stored_visibility",
                    "edge_attributes": "derived",
                }
            }
        ).adjacency
        == "upper_visibility"
    )


def test_save_checkpoint_compiled_atomic_and_rollback(tmp_path, monkeypatch) -> None:
    import training.checkpoint as checkpoint_module

    model = _tiny_model()
    path = _save(tmp_path, torch.compile(model), epoch=7)
    assert all(not k.startswith("_orig_mod.") for k in load_checkpoint(path)["model_state"])

    def fail_save(_state, staged_path) -> None:
        staged_path.write_bytes(b"partial")
        raise RuntimeError("serialization failed")

    with monkeypatch.context() as patch:
        patch.setattr(torch, "save", fail_save)
        with pytest.raises(RuntimeError, match="serialization failed"):
            _save(tmp_path, model, epoch=8)
    assert load_checkpoint(path)["epoch"] == 7 and list(tmp_path.glob(f".{path.name}.*.tmp")) == []

    with monkeypatch.context() as patch:
        patch.setattr(
            checkpoint_module,
            "load_checkpoint",
            lambda _p: (_ for _ in ()).throw(ValueError("bad")),
        )
        with pytest.raises(ValueError, match="bad"):
            _save(tmp_path, model, epoch=8)
    assert load_checkpoint(path)["epoch"] == 7


def test_require_checkpoint_thresholds_and_unsafe_payload_guards(tmp_path) -> None:
    res = require_checkpoint_thresholds(
        {"thresholds": torch.tensor([0.1, 0.5, 1.0])}, num_classes=3
    )
    assert res.dtype == np.float64 and np.allclose(res, [0.1, 0.5, 1.0])
    for bad, msg in (
        ({}, "has no per-class thresholds"),
        ({"thresholds": torch.tensor(0.5)}, "rank-1"),
        ({"thresholds": torch.tensor([0.2])}, "2 classes"),
        ({"thresholds": torch.tensor([0.2, float("nan")])}, "finite"),
        ({"thresholds": torch.tensor([-0.01, 0.5])}, r"in \[0, 1\]"),
    ):
        with pytest.raises(ValueError, match=msg):
            require_checkpoint_thresholds(bad, num_classes=2)

    legacy = tmp_path / "numpy.pt"
    torch.save({"model_state": {"w": torch.zeros(2)}, "thresholds": np.array([0.1, 0.2])}, legacy)
    with pytest.raises(CheckpointFormatError, match="unsafe fallback"):
        load_checkpoint(legacy)

    with pytest.raises(CheckpointFormatError, match="unsupported checkpoint object"):
        save_checkpoint(
            tmp_path / "bad_obj.pt",
            model=_tiny_model(),
            optimizer=torch.optim.AdamW(_tiny_model().parameters()),
            scheduler=ReduceLROnPlateau(torch.optim.AdamW(_tiny_model().parameters())),
            epoch=1,
            metric_dict={"f1/macro": 0.5, "extra": np.float64(0.5)},
            thresholds=np.array([0.2, 0.3, 0.4]),
            class_names=["A", "B", "C"],
            dataset_fingerprint=_FINGERPRINT,
            subgraph_representation=SubgraphRepresentationConfig(),
            split_record=OTHER_FILE_SPLIT_RECORD,
        )


def test_split_record_round_trip_and_rejection(tmp_path) -> None:
    record = SplitRecord(
        name="split_normal",
        sorted_exam_ids_sha256=exam_ids_sha256(np.array(["a", "b", "c"])),
        part=np.array([1, 3, 2], dtype=np.uint8),
    )
    loaded = resolve_split_record(
        load_checkpoint(_save(tmp_path, MinimalModel(), split_record=record))
    )
    assert (
        loaded is not None and loaded.name == "split_normal" and loaded.part.tolist() == [1, 3, 2]
    )

    for bad in (
        ["split_paper"],
        {
            "name": "split_code_v2",
            "sorted_exam_ids_sha256": "0" * 64,
            "part": torch.zeros(2, dtype=torch.uint8),
        },
        {
            "name": "split_paper",
            "sorted_exam_ids_sha256": "0" * 63,
            "part": torch.zeros(2, dtype=torch.uint8),
        },
        {
            "name": "split_paper",
            "sorted_exam_ids_sha256": "0" * 64,
            "part": torch.tensor([0, 4], dtype=torch.uint8),
        },
    ):
        p = tmp_path / "bad_split.pt"
        torch.save(
            {"split": bad, "subgraph_representation": SubgraphRepresentationConfig().model_dump()},
            p,
        )
        with pytest.raises(ValueError, match="'split' payload is malformed"):
            load_checkpoint(p)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_save_checkpoint_canonicalizes_cuda_state_to_cpu(tmp_path) -> None:
    model = _tiny_model().cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    for p in model.parameters():
        p.grad = torch.randn_like(p)
    optimizer.step()
    path = _save(tmp_path, model)
    devices: list[str] = []
    map_tensor_leaves(load_checkpoint(path), lambda t: devices.append(t.device.type))
    assert set(devices) == {"cpu"}
