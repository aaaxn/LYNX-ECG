from __future__ import annotations

import zipfile
from pathlib import Path

import pytest
import torch

from ecg_checkpoint_io import (
    CheckpointFormatError,
    CheckpointLimits,
    load_bounded_weights_checkpoint,
    validate_tensor_payload,
)
from training.checkpoint import load_checkpoint

pytestmark = pytest.mark.unit


def _canonical_payload(**extra) -> dict:
    return {
        "model_state": {"weight": torch.ones(2, dtype=torch.float32)},
        "optimizer_state": {},
        "scheduler_state": {},
        "epoch": 1,
        "metrics": {},
        "thresholds": torch.tensor([0.5], dtype=torch.float64),
        "class_names": ["A"],
        "dataset_fingerprint": {},
        **extra,
    }


def _rewrite_zip(
    source: Path, output: Path, *, transform=None, extra_member: str | None = None
) -> None:
    with zipfile.ZipFile(source) as orig, zipfile.ZipFile(output, "w") as out:
        for info in orig.infolist():
            data = orig.read(info)
            comp = zipfile.ZIP_STORED
            if transform is not None:
                data, comp = transform(info.filename, data)
            out.writestr(info.filename, data, compress_type=comp)
        if extra_member is not None:
            root = orig.infolist()[0].filename.split("/", 1)[0]
            out.writestr(f"{root}/{extra_member}", b"x")


def test_loader_rejects_zip_bombs_oversized_metadata_and_extra_members(tmp_path: Path) -> None:
    source = tmp_path / "source.pt"
    torch.save(_canonical_payload(), source)

    compressed = tmp_path / "compressed.pt"
    _rewrite_zip(
        source,
        compressed,
        transform=lambda n, d: (
            d,
            zipfile.ZIP_DEFLATED if n.endswith("/data.pkl") else zipfile.ZIP_STORED,
        ),
    )
    with pytest.raises((CheckpointFormatError, ValueError), match="compressed"):
        load_checkpoint(compressed)

    oversized = tmp_path / "oversized.pt"
    _rewrite_zip(
        source,
        oversized,
        transform=lambda n, d: (
            b"x" * (16 * 1024**2 + 1) if n.endswith("/data.pkl") else d,
            zipfile.ZIP_STORED,
        ),
    )
    with pytest.raises((CheckpointFormatError, ValueError), match="metadata"):
        load_checkpoint(oversized)

    extra = tmp_path / "extra.pt"
    _rewrite_zip(source, extra, extra_member="unexpected.bin")
    with pytest.raises(CheckpointFormatError, match="unsupported"):
        load_bounded_weights_checkpoint(extra)

    plain = tmp_path / "plain.pt"
    plain.write_bytes(b"not a zip")
    with pytest.raises(CheckpointFormatError, match="PyTorch ZIP"):
        load_bounded_weights_checkpoint(plain)


def test_loader_rejects_tensor_count_rank_dtype_layout_storage_and_depth(tmp_path: Path) -> None:
    many = tmp_path / "many.pt"
    torch.save(_canonical_payload(many=[torch.empty(0) for _ in range(4097)]), many)
    with pytest.raises((CheckpointFormatError, ValueError), match="tensor count"):
        load_checkpoint(many)

    for bad_tensor, msg in (
        (torch.empty((1,) * 9), "rank"),
        (torch.ones(1, dtype=torch.complex64), "dtype"),
        (torch.sparse_coo_tensor(torch.tensor([[0]]), torch.tensor([1.0]), (1,)), "layout"),
    ):
        p = tmp_path / f"bad-{msg}.pt"
        torch.save(_canonical_payload(model_state={"weight": bad_tensor}), p)
        with pytest.raises((CheckpointFormatError, ValueError), match=msg):
            load_checkpoint(p)

    with pytest.raises(CheckpointFormatError, match="storage"):
        validate_tensor_payload(
            {"weight": torch.ones(2, dtype=torch.float32)},
            limits=CheckpointLimits(max_storage_bytes=4),
        )
    nested: object = None
    for _ in range(66):
        nested = [nested]
    with pytest.raises(CheckpointFormatError, match="depth"):
        validate_tensor_payload(nested)
