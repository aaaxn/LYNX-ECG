from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pytest
import torch

from config.train_models import SamplingConfig, TrainPreset
from tests.fixtures.row_order import write_permuted_hdf5
from tests.fixtures.synthetic_graph_hdf5 import write_current_hdf5
from training.hdf5_meta import read_hdf5_meta
from training.loaders import build_loaders
from training.splits import resolve_splits, scorable_exams, write_split_file

pytestmark = pytest.mark.integration

_N_EXAMS = 60
_CLASSES = ("ClassA", "ClassB")
_SAMPLINGS = [
    (SamplingConfig(), None),
    (SamplingConfig(), 8),
    (SamplingConfig(mode="dynamic_pos_neg", n_neg=6), None),
    (SamplingConfig(mode="dynamic_pos_neg", n_neg=6), 8),
]


def _write_files(tmp_path: Path) -> tuple[Path, Path]:
    reference = write_current_hdf5(
        tmp_path / "reference.h5", n_exams=_N_EXAMS, label_names=_CLASSES
    )
    with h5py.File(reference, "r+") as h5:
        labels = h5["exam_labels"][:]
        labels[::3] = 0
        h5["exam_labels"][...] = labels
    order = np.random.default_rng(0).permutation(_N_EXAMS)
    return reference, write_permuted_hdf5(reference, tmp_path / "permuted.h5", order)


def _preset(tmp_path: Path, dataset: Path, split: str) -> TrainPreset:
    split_csv = tmp_path / "split.csv"
    ids = [f"T{i}" for i in range(_N_EXAMS)]
    write_split_file(split_csv, train_ids=ids[:44], val_ids=ids[44:52])
    with split_csv.open("a") as handle:
        handle.writelines(f"{exam_id},test\n" for exam_id in ids[52:])
    return TrainPreset.model_validate(
        {
            "run_name": "t",
            "dataset_path": str(dataset),
            "test_dataset_path": None,
            "split": split,
            "split_paths": {"split_patient_free": str(split_csv)},
            "optim": {"seed": 3},
        }
    )


def _train_batches(dataset: Path, train_idx, val_idx, sampling, block) -> list[tuple]:
    train_loader, _, _ = build_loaders(
        dataset_path=dataset,
        num_leads=2,
        train_idx=train_idx,
        val_idx=val_idx,
        test_idx=np.empty(0, dtype=np.int64),
        batch_size=4,
        num_workers=0,
        distributed=False,
        seed=5,
        device=torch.device("cpu"),
        test_dataset_path=None,
        shuffle_block_exams=block,
        sampling=sampling,
    )
    exam_ids = read_hdf5_meta(dataset).exam_ids
    exam_indices = train_loader.dataset.exam_indices
    batches = []
    for epoch in (0, 1):
        if hasattr(train_loader.sampler, "set_epoch"):
            train_loader.sampler.set_epoch(epoch)
        torch.manual_seed(epoch)
        positions = list(train_loader.batch_sampler)
        torch.manual_seed(epoch)
        for batch_positions, batch in zip(positions, train_loader, strict=True):
            batches.append((exam_ids[exam_indices[batch_positions]].tolist(), batch.y, batch.x))
    return batches


@pytest.mark.parametrize("split", ["split_normal", "split_patient_free"])
def test_row_order_changes_no_split_batch_or_guard(tmp_path, split):
    files = _write_files(tmp_path)
    metas = [read_hdf5_meta(path) for path in files]
    assert sorted(metas[0].exam_ids) == sorted(metas[1].exam_ids)
    assert metas[0].exam_ids.tolist() != metas[1].exam_ids.tolist()
    resolved = [
        resolve_splits(_preset(tmp_path, path, split), meta)
        for path, meta in zip(files, metas, strict=True)
    ]

    for part in ("train_idx", "val_idx", "test_part_idx"):
        reference, permuted = (
            meta.exam_ids[getattr(s, part)].tolist()
            for meta, s in zip(metas, resolved, strict=True)
        )
        assert reference == permuted
        assert reference
    assert resolved[0].record.part.tolist() == resolved[1].record.part.tolist()

    for sampling, block in _SAMPLINGS:
        reference, permuted = (
            _train_batches(path, s.train_idx, s.val_idx, sampling, block)
            for path, s in zip(files, resolved, strict=True)
        )
        assert len(reference) == len(permuted)
        for (ids, y, x), (permuted_ids, permuted_y, permuted_x) in zip(
            reference, permuted, strict=True
        ):
            assert ids == permuted_ids
            assert torch.equal(y, permuted_y)
            assert torch.equal(x, permuted_x)

    record = resolved[0].record
    held_out = sorted(metas[0].exam_ids[resolved[0].test_part_idx])
    seen = resolved[0].train_idx.size + resolved[0].val_idx.size
    for path, meta in zip(files, metas, strict=True):
        with pytest.raises(ValueError, match=rf"{seen} selected exams .* train or val exams"):
            scorable_exams(record, meta, dataset_path=path, exam_ids=None, test_part=False)
        test_part = scorable_exams(record, meta, dataset_path=path, exam_ids=None, test_part=True)
        assert sorted(meta.exam_ids[test_part]) == held_out
