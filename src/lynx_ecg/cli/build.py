"""``dataset`` CLI: build a LYNX-ECG HDF5 dataset."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from contextlib import ExitStack
from pathlib import Path

from rich.console import Console
from rich.progress import BarColumn, Progress, TextColumn, TimeElapsedColumn, TimeRemainingColumn

from lynx_ecg.config.dataset import DatasetConfig, load_config
from lynx_ecg.data.filename import derive_dataset_filename, derive_output_path, derive_reports_dir
from lynx_ecg.data.pipeline import BuildAbortError, build_dataset
from lynx_ecg.data.qa import GraphQAError


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="dataset", description="Build a LYNX-ECG HDF5 dataset.")
    p.add_argument("--config", required=True, type=Path, help="JSON of configs/dataset")
    p.add_argument("--jobs", type=int, help="processes, -1 for all cores")
    p.add_argument("--chunk-size", type=int, help="exams sorted and checked together")
    p.add_argument("--overwrite", action="store_true", help="replace an existing output file")
    p.add_argument("--output", type=Path, help="default: a name derived from the config")
    p.add_argument("--limit-exams", type=int, help="build only the first exams")
    p.add_argument(
        "--no-sort-output", action="store_true", help="keep the source order inside a chunk"
    )
    p.add_argument("--packed-source", type=Path, help="CODE-100 packed by pack_code100.py")
    p.add_argument(
        "--repo-root", type=Path, help="folder of the derived paths, default: the current one"
    )
    args = p.parse_args(argv)
    console = Console()
    try:
        data = load_config(args.config).model_dump()
        if args.limit_exams is not None:
            data["limit_exams"] = args.limit_exams
        if args.output is not None:
            data["output_path"] = str(args.output)
        for k, v in (
            ("jobs", args.jobs),
            ("chunk_size", args.chunk_size),
            ("overwrite", True if args.overwrite else None),
            ("sort_output", False if args.no_sort_output else None),
        ):
            if v is not None:
                data["build"][k] = v
        config = DatasetConfig.model_validate(data)
    except Exception as exc:
        console.print(f"[red]Config error:[/red] {exc}")
        return 2

    repo_root = args.repo_root or Path.cwd()
    output_path = derive_output_path(config, repo_root=repo_root)
    reports_dir = derive_reports_dir(config, repo_root=repo_root)
    console.print(f"[bold]Building[/bold] {derive_dataset_filename(config)} -> {output_path}")

    with ExitStack() as stack:

        def _progress(total: int | None):
            if not sys.stdout.isatty():
                return None
            bar = stack.enter_context(
                Progress(
                    TextColumn("[bold blue]{task.description}"),
                    BarColumn(),
                    TextColumn("{task.completed}"),
                    TimeElapsedColumn(),
                    TimeRemainingColumn(),
                    console=console,
                )
            )
            task = bar.add_task("Processing", total=total)
            return lambda n: bar.advance(task, advance=n)

        try:
            kept, skipped, elapsed = build_dataset(
                config,
                repo_root=repo_root,
                packed_source=args.packed_source,
                progress_factory=_progress,
            )
        except BuildAbortError as exc:
            console.print(f"[red]Build aborted:[/red] {exc}")
            return exc.exit_code
        except GraphQAError as exc:
            console.print(f"[red]Build aborted:[/red] QA failed: {exc}")
            return 1
        except (ValueError, FileNotFoundError, FileExistsError) as exc:
            console.print(f"[red]Build error:[/red] {exc}")
            return 2

    console.print(
        f"[green]Done[/green] {kept} kept / {skipped} skipped in {elapsed}s -> {output_path} (reports: {reports_dir})"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
