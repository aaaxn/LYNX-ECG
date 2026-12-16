"""``train`` CLI: build dataset, model, run train + evaluate.

Each run writes to ``<results_dir>/<run_name>_<split>_s<seed>/``.

When ``--launcher ddp`` is set and the process is NOT already under
``torchrun`` (no ``RANK`` / ``WORLD_SIZE`` in env), the CLI re-exec's itself
under ``torchrun --nproc_per_node=<gpus>``. Once re-entered, RANK is set and
the normal DDP path runs. ``--ddp-devices "0,1"`` sets ``CUDA_VISIBLE_DEVICES``
on the relaunched process tree.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any, get_args

import numpy as np
import torch

from config.train_models import TrainPreset, load_train_preset
from config.vocabulary import SplitName
from training import ddp
from training.checkpoint import load_checkpoint, load_model_state, validate_resume_checkpoint
from training.evaluate import evaluate_test, require_final_metrics
from training.hdf5_meta import (
    assert_model_meta_compatible,
    read_hdf5_meta,
    require_compatible_dataset,
)
from training.inference import resolve_device
from training.loaders import build_loaders
from training.run_summary import (
    RepresentationProvenance,
    build_run_summary,
    format_run_summary,
    write_preset_snapshot,
    write_run_summary,
)
from training.splits import resolve_splits
from training.train import train, validate_resume_optim_and_scheduler, write_history_json


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the hierarchical ECG graph classifier.")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--config", type=Path, help="Path to a JSON training preset.")
    src.add_argument("--preset", type=str, help="Name of a preset under configs/train/<name>.json.")
    parser.add_argument(
        "--dataset-path",
        type=Path,
        default=None,
        help="Override the dataset HDF5 path (else read from preset).",
    )
    parser.add_argument(
        "--test-dataset-path",
        type=Path,
        default=None,
        help="Override the test dataset HDF5 path (else read from preset).",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=None,
        help="Override the root output directory (else read from preset).",
    )
    parser.add_argument(
        "--launcher",
        choices=("single", "ddp"),
        default=None,
        help="Override preset.ddp.launcher.",
    )
    parser.add_argument(
        "--gpus",
        type=int,
        default=None,
        help="Override preset.ddp.gpus (sanity check vs torchrun).",
    )
    parser.add_argument(
        "--ddp-devices",
        type=str,
        default=None,
        help="Comma-separated CUDA device ids, one per rank. The torchrun relaunch "
        "exports them as CUDA_VISIBLE_DEVICES. Ignored when the process already runs "
        "under torchrun.",
    )
    parser.add_argument("--seed", type=int, default=None, help="Override preset.optim.seed.")
    parser.add_argument("--epochs", type=int, default=None, help="Override preset.optim.epochs.")
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="Path to a checkpoint (.pt) to resume training from (restores model, "
        "optimizer, scheduler, and epoch counter; requires matching dataset, "
        "representation, split, and model architecture).",
    )
    parser.add_argument(
        "--resume-from-ema",
        action="store_true",
        help="Allow warm continuation from a pre-existing EMA checkpoint that lacks "
        "'live_model_state' (initializes live & EMA weights from EMA and zeroes AdamW "
        "first moments while keeping second-moment variance).",
    )
    parser.add_argument(
        "--split",
        choices=get_args(SplitName),
        default=None,
        help="Override preset.split. A file split reads its CSV from preset.split_paths.",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cuda", "cpu"),
        default="auto",
        help="Device selection (default 'auto' picks CUDA if available).",
    )
    return parser.parse_args(argv)


def _resolve_preset_path(args: argparse.Namespace) -> Path:
    if args.config is not None:
        return Path(args.config)
    return Path("configs/train") / f"{args.preset}.json"


def _apply_overrides(preset: TrainPreset, args: argparse.Namespace) -> TrainPreset:
    payload = preset.model_dump()
    if args.dataset_path is not None:
        payload["dataset_path"] = str(args.dataset_path)
    if args.test_dataset_path is not None:
        payload["test_dataset_path"] = str(args.test_dataset_path)
    if args.results_dir is not None:
        payload["results_dir"] = str(args.results_dir)
    if args.launcher is not None:
        payload["ddp"]["launcher"] = args.launcher
    if args.gpus is not None:
        payload["ddp"]["gpus"] = int(args.gpus)
    if args.seed is not None:
        payload["optim"]["seed"] = int(args.seed)
    if args.epochs is not None:
        payload["optim"]["epochs"] = int(args.epochs)
    if args.split is not None:
        payload["split"] = args.split
    return TrainPreset.model_validate(payload)


def _relaunch_under_torchrun(
    args: argparse.Namespace, preset: TrainPreset, argv: Sequence[str] | None
) -> None:
    forwarded = list(argv) if argv is not None else sys.argv[1:]
    cmd = [
        "torchrun",
        f"--nproc_per_node={int(preset.ddp.gpus)}",
        "-m",
        "cli.train",
        *forwarded,
    ]
    env = os.environ.copy()
    if args.ddp_devices is not None:
        devices = [device.strip() for device in args.ddp_devices.split(",")]
        if any(not device for device in devices):
            raise ValueError(
                f"--ddp-devices contains an empty device id: {args.ddp_devices!r}. "
                "Pass a comma-separated list with no empty entries."
            )
        if len(set(devices)) != len(devices):
            raise ValueError(
                f"--ddp-devices contains duplicate device ids: {args.ddp_devices!r}. "
                "Each torchrun rank requires a distinct visible GPU."
            )
        if len(devices) != int(preset.ddp.gpus):
            raise ValueError(
                f"--ddp-devices lists {len(devices)} device id(s) "
                f"({args.ddp_devices!r}) but preset.ddp.gpus={int(preset.ddp.gpus)}. "
                f"torchrun would spawn {int(preset.ddp.gpus)} ranks over "
                f"{len(devices)} visible GPU(s), causing rank/device collisions or "
                f"idle GPUs. Pass exactly {int(preset.ddp.gpus)} comma-separated "
                f"device ids, or align --gpus / ddp.gpus with the device list."
            )
        env["CUDA_VISIBLE_DEVICES"] = ",".join(devices)
    print(f"[train] re-launching under torchrun: {' '.join(cmd)}", file=sys.stderr)
    os.execvpe(cmd[0], cmd, env)


def _assert_world_size_matches(preset: TrainPreset) -> None:
    actual = int(os.environ["WORLD_SIZE"])
    expected = int(preset.ddp.gpus)
    if actual != expected:
        raise ValueError(
            f"DDP world-size mismatch: torchrun set WORLD_SIZE={actual} but "
            f"preset.ddp.gpus={expected}. On a single node these MUST be equal. "
            f"Relaunch with `torchrun --nproc_per_node={expected} -m cli.train ...` "
            f"(or drop the manual torchrun and let `--launcher ddp` self-relaunch), "
            f"or set ddp.gpus={actual} in the preset (equivalently pass --gpus {actual}). "
            f"Refusing to start: loaders would shard across {actual} ranks while the "
            f"run config and summary claim {expected}. Multi-node / elastic runs "
            f"(WORLD_SIZE != per-node gpus) are not supported."
        )


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    preset_path = _resolve_preset_path(args)
    preset = _apply_overrides(load_train_preset(preset_path), args)

    already_under_torchrun = "RANK" in os.environ and "WORLD_SIZE" in os.environ
    if preset.ddp.launcher == "ddp" and not already_under_torchrun:
        _relaunch_under_torchrun(args, preset, argv)
        return 2

    if preset.ddp.launcher == "ddp" and already_under_torchrun:
        _assert_world_size_matches(preset)

    distributed = ddp.init_distributed() if preset.ddp.launcher == "ddp" else False

    device = resolve_device(args.device)

    meta = read_hdf5_meta(Path(preset.dataset_path))
    assert_model_meta_compatible(preset.model, meta)
    num_classes = meta.num_classes
    num_leads = meta.num_leads
    class_names = meta.class_names

    splits = resolve_splits(preset, meta)
    train_idx, val_idx, test_idx = splits.train_idx, splits.val_idx, splits.test_idx
    test_meta = splits.test_meta
    test_dataset_path = None if preset.test_dataset_path is None else Path(preset.test_dataset_path)

    if args.resume_from_ema and args.resume is None:
        raise ValueError("--resume-from-ema requires --resume")

    train_loader, val_loader, test_loader = build_loaders(
        dataset_path=Path(preset.dataset_path),
        num_leads=num_leads,
        train_idx=train_idx,
        val_idx=val_idx,
        test_idx=test_idx,
        batch_size=preset.optim.batch_size,
        num_workers=preset.optim.num_workers,
        distributed=distributed,
        seed=preset.optim.seed,
        device=device,
        test_dataset_path=test_dataset_path,
        shuffle_block_exams=preset.optim.shuffle_block_exams,
        eval_batch_size=preset.optim.eval_batch_size,
        symmetrize_edges=preset.symmetrize_edges,
        subgraph_representation=preset.subgraph_representation,
        sampling=preset.sampling,
        beat_timing=preset.model.beat_timing,
        augment=preset.augment,
    )

    torch.manual_seed(preset.optim.seed)
    base_model = preset.model.build(num_classes=num_classes, num_leads=num_leads).to(device)
    run_dir = Path(preset.results_dir) / f"{preset.run_name}_{preset.split}_s{preset.optim.seed}"

    resume_state: dict[str, Any] | None = None
    resume_epoch: int | None = None
    if args.resume is not None:
        resume_state = load_checkpoint(args.resume)
        require_compatible_dataset(
            resume_state,
            Path(preset.dataset_path),
            ckpt_label="resume checkpoint",
        )
        expected_hparams = getattr(base_model, "hparams", None)
        resume_epoch = validate_resume_checkpoint(
            resume_state,
            target_epochs=preset.optim.epochs,
            symmetrize_edges=preset.symmetrize_edges,
            subgraph_representation=preset.subgraph_representation,
            split_record=splits.record,
            expected_hparams=expected_hparams,
            ema_enabled=preset.optim.ema_decay is not None,
            allow_ema_warm_resume=bool(args.resume_from_ema),
        )
        steps_per_epoch = math.ceil(len(train_loader) / preset.optim.gradient_accumulation_steps)
        validate_resume_optim_and_scheduler(
            resume_state,
            optim=preset.optim,
            steps_per_epoch=steps_per_epoch,
        )
        for fname in ("best_f1_val.pt", "best_pr_auc_val.pt"):
            existing = run_dir / fname
            if existing.exists():
                existing_state = load_checkpoint(existing)
                require_compatible_dataset(
                    existing_state,
                    Path(preset.dataset_path),
                    ckpt_label=f"existing {fname}",
                )
                validate_resume_checkpoint(
                    existing_state,
                    target_epochs=resume_epoch,
                    symmetrize_edges=preset.symmetrize_edges,
                    subgraph_representation=preset.subgraph_representation,
                    split_record=splits.record,
                    expected_hparams=expected_hparams,
                    ema_enabled=False,
                    allow_equal_epoch=True,
                    label=f"existing {fname}",
                )
        state_key = "live_model_state" if "live_model_state" in resume_state else "model_state"
        load_model_state(base_model, resume_state, key=state_key)

    model = ddp.wrap_and_compile_model(
        base_model,
        use_compile=preset.optim.compile,
    )

    if ddp.is_main_process():
        run_dir.mkdir(parents=True, exist_ok=True)

    if ddp.is_main_process():
        train_ds = train_loader.dataset
        graphs_per_exam = (train_ds.exam_to_graph_end - train_ds.exam_to_graph_start).astype(
            np.int64
        )
        edges_per_exam = train_ds.effective_edges_per_exam()
        summary = build_run_summary(
            preset=preset,
            dataset_path=preset.dataset_path,
            sampling_rate=meta.sampling_rate,
            total_exams=meta.total_exams,
            total_graphs=meta.total_graphs,
            num_leads=num_leads,
            class_names=class_names,
            exam_labels=meta.exam_labels,
            graphs_per_exam=graphs_per_exam,
            train_idx=train_idx,
            val_idx=val_idx,
            test_idx=np.empty(0, dtype=np.int64),
            device=str(device),
            world_size=ddp.world_size(),
            representation_provenance=RepresentationProvenance(
                graph_type=meta.graph_type,
                graph_x_axis=meta.graph_x_axis,
                node_reduction=dict(meta.node_reduction),
            ),
            edges_per_exam=edges_per_exam,
            model_parameter_count=sum(parameter.numel() for parameter in base_model.parameters()),
            trainable_parameter_count=sum(
                parameter.numel()
                for parameter in base_model.parameters()
                if parameter.requires_grad
            ),
        )
        test_part_labels = meta.exam_labels[splits.test_part_idx]
        split_summary: dict[str, Any] = {"name": splits.name}
        if splits.name != "split_normal":
            split_summary["path"] = preset.split_paths[splits.name]
        split_summary["ids_absent_from_dataset"] = splits.ids_absent
        split_summary["test_part"] = {
            "exams": int(splits.test_part_idx.size),
            "positives": {
                cls_name: int(test_part_labels[:, cls_idx].sum())
                for cls_idx, cls_name in enumerate(class_names)
            },
        }
        summary["split"] = split_summary
        if test_loader is not None and test_meta is not None:
            test_ds = test_loader.dataset
            test_graphs = (test_ds.exam_to_graph_end - test_ds.exam_to_graph_start).astype(np.int64)
            summary["splits"]["test"] = {
                "exams": test_meta.total_exams,
                "graphs": int(test_graphs.sum()),
                "subgraph_edges": int(test_ds.effective_edges_per_exam().sum()),
            }
            summary["test_dataset"] = {
                "path": str(preset.test_dataset_path),
                "exams": test_meta.total_exams,
                "beat_graphs": test_meta.total_graphs,
            }
            test_labels = test_meta.exam_labels
            test_total = test_meta.total_exams
            for cls_idx, cls_name in enumerate(class_names):
                count = int(test_labels[:, cls_idx].sum())
                summary["prevalence"][cls_name]["test"] = {
                    "count": count,
                    "pct": float(count) / test_total * 100.0 if test_total > 0 else 0.0,
                }
        if args.resume is not None and resume_epoch is not None:
            summary["resumed_from"] = str(args.resume)
            summary["resumed_epoch"] = resume_epoch
            if args.resume_from_ema:
                summary["resumed_from_ema_warm"] = True
        write_run_summary(summary, run_dir / "run_summary.json")
        write_preset_snapshot(preset, run_dir / "preset.json")
        print(format_run_summary(summary), flush=True)

    result = train(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optim=preset.optim,
        class_names=class_names,
        dataset_fingerprint=meta.fingerprint,
        device=device,
        ckpt_dir=run_dir,
        symmetrize_edges=preset.symmetrize_edges,
        subgraph_representation=preset.subgraph_representation,
        split_record=splits.record,
        resume_state=resume_state,
        resume_path=args.resume,
        allow_ema_warm_resume=bool(args.resume_from_ema),
    )

    if ddp.is_main_process():
        write_history_json(result.history, run_dir / "history.json")

    ddp.barrier()

    ckpt_path = run_dir / "best_f1_val.pt"
    if not ckpt_path.exists():
        if ddp.is_main_process():
            print(
                f"[train] WARN: {ckpt_path} not produced (val f1/macro never finite-improved); "
                "skipping final test evaluation.",
                file=sys.stderr,
            )
        ddp.shutdown_distributed()
        return 1

    if test_loader is None:
        if ddp.is_main_process():
            print(
                f"[train] best val f1/macro={result.best_f1_val:.4f}, "
                f"best val pr_auc/macro={result.best_pr_auc_val:.4f}; no test set"
            )
        ddp.shutdown_distributed()
        return 0

    test_metrics = evaluate_test(
        model=model,
        test_loader=test_loader,
        ckpt_path=ckpt_path,
        class_names=class_names,
        device=device,
        out_json=run_dir / "test_metrics.json",
    )
    test_metrics = require_final_metrics(test_metrics, label="test metrics")
    if ddp.is_main_process():
        print(
            f"[train] best val f1/macro={result.best_f1_val:.4f}, "
            f"best val pr_auc/macro={result.best_pr_auc_val:.4f}; "
            f"test f1/macro={test_metrics['f1/macro']:.4f}, "
            f"test pr_auc/macro={test_metrics['pr_auc/macro']:.4f}, "
            f"test auroc/macro={test_metrics['auroc/macro']:.4f}"
        )

    ddp.shutdown_distributed()
    return 0


if __name__ == "__main__":
    sys.exit(main())
