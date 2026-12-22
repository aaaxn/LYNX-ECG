"""``train``: fit a model from a JSON preset, keep the best checkpoints, score the test set."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import get_args

import torch

from lynx_ecg.config.training import SplitName, TrainPreset, load_train_preset
from lynx_ecg.evaluation.predict import evaluate, resolve_device
from lynx_ecg.files import write_json_atomic
from lynx_ecg.training import ddp
from lynx_ecg.training.checkpoint import Checkpoint, TrainingData
from lynx_ecg.training.dataset import ExamGraphDataset, evaluation_loader, training_loader
from lynx_ecg.training.graph_file import GraphFile
from lynx_ecg.training.loop import BEST_CHECKPOINTS, require_resumable, steps_per_epoch, train
from lynx_ecg.training.run_summary import build_run_summary, print_run_summary
from lynx_ecg.training.splits import held_out_exams, resolve_split


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="train", description="Train LYNX-ECG.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--config", type=Path, help="JSON training preset")
    source.add_argument("--preset", help="name of a preset in configs/train")
    parser.add_argument("--resume", type=Path, help="checkpoint to continue from")
    parser.add_argument(
        "--resume-from-ema",
        action="store_true",
        help="continue from the averaged weights of a checkpoint that has no others",
    )
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--ddp-devices", help="CUDA devices of a ddp run, such as 0,1")
    preset = parser.add_argument_group("values that replace those of the preset")
    preset.add_argument("--dataset-path")
    preset.add_argument("--test-dataset-path")
    preset.add_argument("--results-dir")
    preset.add_argument("--split", choices=get_args(SplitName))
    preset.add_argument("--launcher", choices=("single", "ddp"), dest="ddp.launcher")
    preset.add_argument("--gpus", type=int, dest="ddp.gpus")
    preset.add_argument("--seed", type=int, dest="optim.seed")
    preset.add_argument("--epochs", type=int, dest="optim.epochs")
    args = parser.parse_args(argv)
    if args.resume_from_ema and args.resume is None:
        parser.error("--resume-from-ema needs --resume")
    replaced = {action.dest for action in preset._group_actions}
    args.overrides = {k: v for k, v in vars(args).items() if k in replaced and v is not None}
    return args


def _relaunch_with_torchrun(preset: TrainPreset, devices: str | None, argv: Sequence[str]) -> None:
    env = os.environ.copy()
    if devices is not None:
        names = [name.strip() for name in devices.split(",")]
        if "" in names or len(set(names)) != len(names) or len(names) != preset.ddp.gpus:
            raise ValueError(
                f"--ddp-devices {devices} must name {preset.ddp.gpus} devices, once each"
            )
        env["CUDA_VISIBLE_DEVICES"] = ",".join(names)
    command = ["torchrun", f"--nproc_per_node={preset.ddp.gpus}", "-m", "lynx_ecg.cli.train"]
    os.execvpe(command[0], [*command, *argv], env)


def _run(preset: TrainPreset, args: argparse.Namespace) -> int:
    device = resolve_device(args.device)
    file = GraphFile.read(preset.dataset_path)
    file.require_model_inputs(preset.model)
    split, absent = resolve_split(preset, file)
    representation = preset.subgraph_representation
    data = TrainingData(file.fingerprint, representation, split)
    train_set = ExamGraphDataset(file, split.part("train", file), representation, preset.augment)
    val_set = ExamGraphDataset(file, split.part("val", file), representation)
    train_loader = training_loader(train_set, preset, device)
    val_loader = evaluation_loader(val_set, preset, device)
    test_file = test_loader = None
    if preset.test_dataset_path is not None:
        test_file = GraphFile.read(preset.test_dataset_path)
        test_file.require_same_data(file.fingerprint, preset.dataset_path)
        test_set = ExamGraphDataset(test_file, held_out_exams(split, test_file), representation)
        test_loader = evaluation_loader(test_set, preset, device)

    torch.manual_seed(preset.optim.seed)
    names = file.class_names
    model = preset.model.build(num_classes=len(names), num_leads=file.num_leads).to(device)
    run_dir = Path(preset.results_dir) / f"{preset.run_name}_{preset.split}_s{preset.optim.seed}"
    resume = None
    if args.resume is not None:
        resume = Checkpoint.load(args.resume)
        resume.require_same_run(data, model)
        epoch_steps = steps_per_epoch(train_loader, preset.optim)
        require_resumable(resume, preset.optim, epoch_steps, from_ema=args.resume_from_ema)
        for path in (run_dir / name for name in BEST_CHECKPOINTS.values()):
            if path.exists():
                (earlier := Checkpoint.load(path)).require_same_run(data, model)
                if earlier.epoch > resume.epoch:
                    raise ValueError(f"{path} is from epoch {earlier.epoch}, after {args.resume}")
        model.load_state_dict(resume.state.get("live_model_state", resume.state["model_state"]))

    if ddp.is_main_process():
        summary = build_run_summary(preset, file, split, absent, test_file, model, device)
        if resume is not None:
            summary |= {"resumed_from": str(args.resume), "resumed_epoch": resume.epoch}
            if args.resume_from_ema:
                summary["resumed_from_ema_warm"] = True
        run_dir.mkdir(parents=True, exist_ok=True)
        write_json_atomic(run_dir / "run_summary.json", summary, overwrite=True)
        write_json_atomic(run_dir / "preset.json", preset.model_dump(), overwrite=True)
        print_run_summary(summary)

    wrapped = ddp.wrap_and_compile(model, compile_model=preset.optim.compile)
    best = train(
        wrapped, train_loader, val_loader, preset.optim, data, run_dir, device, resume=resume
    )
    ddp.barrier()
    best_path = run_dir / BEST_CHECKPOINTS["f1/macro"]
    if not best_path.exists():
        print("validation F1 was never defined, so there is no checkpoint", file=sys.stderr)
        return 1
    results = {f"val {metric}": value for metric, value in best.items()}
    if test_loader is not None:
        checkpoint = Checkpoint.load(best_path)
        model.load_state_dict(checkpoint.state["model_state"])
        report = evaluate(
            model, test_loader, device, names, thresholds=checkpoint.thresholds, desc="test"
        )
        report.require_finite()
        results |= {f"test {metric}": report.metrics[metric] for metric in best}
        if ddp.is_main_process():
            write_json_atomic(
                run_dir / "test_metrics.json",
                {
                    "ckpt_path": str(best_path),
                    "threshold": report.thresholds.tolist(),
                    "threshold_source": "ckpt",
                    "metrics": report.metrics,
                    "epoch_at_save": checkpoint.epoch,
                },
                overwrite=True,
            )
    if ddp.is_main_process():
        print(json.dumps({name: round(value, 4) for name, value in results.items()}))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    args = _parse_args(argv)
    path = args.config or Path("configs/train") / f"{args.preset}.json"
    preset = load_train_preset(path, args.overrides)
    if preset.ddp.launcher == "ddp":
        world_size = os.environ.get("WORLD_SIZE")
        if world_size is None:
            _relaunch_with_torchrun(preset, args.ddp_devices, argv)
        if world_size != str(preset.ddp.gpus):
            raise ValueError(f"torchrun started {world_size} processes, not {preset.ddp.gpus}")
        ddp.init_distributed()
    status = _run(preset, args)
    ddp.shutdown_distributed()
    return status


if __name__ == "__main__":
    sys.exit(main())
