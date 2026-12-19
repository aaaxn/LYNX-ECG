"""``dataset`` CLI: build an HDF5 satisfying the current dataset contract."""

from __future__ import annotations

import argparse
import multiprocessing
import os
import shutil
import signal
import sys
import tempfile
import time
from collections import deque
from collections.abc import Callable, Iterator, Sequence, Sized
from concurrent.futures import Future, ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import nullcontext
from itertools import batched, chain
from pathlib import Path
from typing import Any, cast

import joblib
import numpy as np
from rich.console import Console
from rich.progress import (
    BarColumn,
    Progress,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)

from config.models import DatasetConfig, load_config
from dataset import __version__
from dataset.filename import (
    derive_dataset_filename,
    derive_output_path,
    derive_reports_dir,
)
from dataset.hdf5_writer import (
    BULK_DATASETS,
    DatasetWriter,
    next_carry,
)
from dataset.labels import LabelContractError
from dataset.limb_leads import LeadOrderError, check_limb_lead_residuals
from dataset.loaders import get_loader
from dataset.pipeline import (
    BlockOutput,
    SampleBlock,
    encode_block,
    load_block_array,
    process_block,
    validate_label_chunk,
)
from dataset.prefetch import prefetch_iter
from dataset.qa import GraphQAError, validate_dataset
from dataset.report import BuildReport
from ecg_artifact_io import staged_artifact


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="dataset", description="Build a LYNX-ECG HDF5 satisfying the current dataset contract."
    )
    p.add_argument("--config", required=True, type=Path, help="Path to a DatasetConfig JSON.")
    p.add_argument("--jobs", type=int, default=None, help="Parallel workers (-1 = all cores).")
    p.add_argument("--chunk-size", type=int, default=None, help="Exams per processing chunk.")
    p.add_argument("--overwrite", action="store_true", help="Overwrite existing HDF5 output.")
    p.add_argument("--output", type=Path, default=None, help="Override derived output filename.")
    p.add_argument("--limit-exams", type=int, default=None, help="Override config.limit_exams.")
    p.add_argument("--no-sort-output", action="store_true", help="Disable within-chunk sorting.")
    p.add_argument("--packed-source", type=Path, default=None, help="CODE-100 packed source dir.")
    p.add_argument("--repo-root", type=Path, default=None, help="Repo root for derived paths.")
    return p.parse_args(argv)


def _apply_overrides(config: DatasetConfig, args: argparse.Namespace) -> DatasetConfig:
    updates: dict[str, Any] = {
        k: v
        for k, v in (
            ("limit_exams", None if args.limit_exams is None else int(args.limit_exams)),
            ("output_path", None if args.output is None else str(args.output)),
        )
        if v is not None
    }
    build_updates = {
        k: v
        for k, v in (
            ("jobs", None if args.jobs is None else int(args.jobs)),
            ("chunk_size", None if args.chunk_size is None else int(args.chunk_size)),
            ("overwrite", True if args.overwrite else None),
            ("sort_output", False if args.no_sort_output else None),
        )
        if v is not None
    }
    if build_updates:
        updates["build"] = config.build.model_copy(update=build_updates)
    if updates:
        config = config.model_copy(update=updates)
    return DatasetConfig.model_validate(config.model_dump())


def _iter_loader_batches(loader, batch_size: int):
    iter_batches = getattr(loader, "iter_batches", None)
    if callable(iter_batches):
        yield from iter_batches(batch_size=batch_size)
        return

    yield from (list(b) for b in batched(loader, batch_size))


def _exam_sort_key(exam_id: str) -> tuple[int, object]:
    """Sort decimal exam IDs numerically before non-decimal strings."""
    return (0, int(exam_id)) if exam_id.isdecimal() else (1, exam_id)


BLOCK_EXAMS = 256


class _InlinePool:
    def submit(self, fn: Callable, *args) -> Future:
        future: Future = Future()
        future.set_result(fn(*args))
        return future

    def map(self, fn: Callable, *iterables):
        return map(fn, *iterables)


def _exam_chunks(loader, config: DatasetConfig, map_fn: Callable) -> Iterator[list]:
    chunk_size = int(config.build.chunk_size)
    sort_output = config.build.sort_output
    if hasattr(loader, "scan"):
        whole = loader.scan(map_fn)
        n = len(whole)
        for lo in range(0, n, chunk_size):
            order = list(range(lo, min(lo + chunk_size, n)))
            if sort_output:
                order.sort(key=lambda i: _exam_sort_key(str(whole.exam_ids[i])))
            yield [whole.take(part) for part in batched(order, BLOCK_EXAMS)]
        return
    for chunk in prefetch_iter(_iter_loader_batches(loader, batch_size=chunk_size), depth=1):
        if sort_output:
            chunk.sort(key=lambda s: _exam_sort_key(s.exam_id))
        yield [SampleBlock(tuple(part)) for part in batched(chunk, BLOCK_EXAMS)]


def _dataset_writer(
    path: Path,
    config: DatasetConfig,
    label_taxonomy: str,
    label_names: tuple[str, ...],
) -> DatasetWriter:
    return DatasetWriter(
        path,
        config=config,
        label_taxonomy=label_taxonomy,
        label_names=label_names,
        created_by_version=__version__,
        overwrite=True,
    )


class _BlockWriter:
    def __init__(self, writer: DatasetWriter, rep: BuildReport) -> None:
        self.writer = writer
        self.rep = rep
        self.carries = {name: col.carry for name, col in writer.columns.items()}
        self.cleaner = ThreadPoolExecutor(1)
        self.removals: list[Future] = []
        self.exams_kept = 0
        self.exams_skipped = 0
        self.residuals: list[np.ndarray] = []

    def tables(self, out: BlockOutput, chunk_index: int, last_in_chunk: bool) -> dict:
        self.rep.append_skips(out.skips)
        self.rep.add_counts(out.counts)
        self.exams_kept += out.exams_kept
        self.exams_skipped += out.exams_skipped
        self.residuals.append(out.limb_residuals)
        if last_in_chunk:
            check_limb_lead_residuals(
                np.concatenate(self.residuals), context=f"source chunk {chunk_index}"
            )
            self.residuals = []
        if out.exam_ids:
            self.writer.append_compact_exams(
                exam_ids=out.exam_ids,
                patient_ids=out.patient_ids,
                strat_folds=out.strat_folds,
                labels=out.labels,
                source_rates=out.source_rates,
                exam_scale=out.exam_scale,
                exam_lead_mask=out.exam_lead_mask,
                exam_lead_polarity=out.exam_lead_polarity,
                exam_n_edges=out.exam_n_edges,
                beats_per_exam=out.beats_per_exam,
                graphs_per_exam=out.graphs_per_exam,
                nodes_per_exam=out.nodes_per_exam,
                beat_start=np.array(load_block_array(out.directory, "beat_start"), copy=True),
                beat_end=np.array(load_block_array(out.directory, "beat_end"), copy=True),
                beat_rpeak=np.array(load_block_array(out.directory, "beat_rpeak"), copy=True),
            )
        for name, n_rows in out.rows.items():
            self.writer.columns[name].n_rows += n_rows
        carries = self.carries
        self.carries = {
            name: next_carry(carries[name], load_block_array(out.directory, name), axis)
            if out.rows[name]
            else carries[name]
            for name, axis in BULK_DATASETS.items()
        }
        return carries

    def chunks(self, out: BlockOutput, encoded: dict) -> None:
        for name, (sizes, masks) in encoded.items():
            if sizes.size:
                payloads = np.memmap(out.directory / f"{name}.chunks", dtype=np.uint8, mode="r")
                self.writer.columns[name].write(memoryview(payloads), sizes, masks)
                del payloads
        self.removals.append(self.cleaner.submit(shutil.rmtree, out.directory))

    def close(self) -> tuple[int, int, int]:
        for name, carry in self.carries.items():
            self.writer.columns[name].carry = carry
        self.writer.finalize()
        self.cleaner.shutdown()
        for removal in self.removals:
            removal.result()
        return self.writer.n_graphs, self.writer.n_nodes, self.writer.n_edges

    def __enter__(self) -> _BlockWriter:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.cleaner.shutdown()
        self.writer.__exit__(exc_type, exc, tb)


def _run_blocks(
    chunks: Iterator[list],
    pool,
    block_writer: _BlockWriter,
    config: DatasetConfig,
    label_names: tuple[str, ...],
    label_taxonomy: str,
    scratch: Path,
    max_inflight: int,
    advance: Callable[[int], None] | None,
) -> None:
    processing: deque[tuple[int, bool, int, Future]] = deque()
    encoding: deque[tuple[BlockOutput, Future]] = deque()
    compression = config.build.compression

    def finish_processing() -> None:
        chunk_index, last, n_exams, future = processing.popleft()
        out = future.result()
        carries = block_writer.tables(out, chunk_index, last)
        encoding.append((out, pool.submit(encode_block, out.directory, carries, compression)))
        if advance is not None:
            advance(n_exams)

    def finish_encoding() -> None:
        out, future = encoding.popleft()
        block_writer.chunks(out, future.result())

    def make_room(limit: int) -> None:
        while len(processing) + len(encoding) >= limit:
            if encoding and (encoding[0][1].done() or not processing):
                finish_encoding()
            else:
                finish_processing()

    n_blocks = 0
    for chunk_index, blocks in enumerate(chunks):
        for block_index, block in enumerate(blocks):
            make_room(max_inflight)
            future = pool.submit(
                process_block,
                block,
                config,
                label_names,
                label_taxonomy,
                scratch / f"block{n_blocks:07d}",
                f"source chunk {chunk_index}",
            )
            processing.append((chunk_index, block_index == len(blocks) - 1, len(block), future))
            n_blocks += 1
    make_room(1)


def _scratch_root() -> Path:
    shm = Path("/dev/shm")
    root = shm if shm.is_dir() and os.access(shm, os.W_OK) else None
    return Path(tempfile.mkdtemp(prefix="ecg-build-", dir=root))


class _BuildNotPublishError(Exception):
    def __init__(self, return_code: int) -> None:
        super().__init__(return_code)
        self.return_code = return_code


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    console = Console()

    try:
        config = load_config(args.config)
        config = _apply_overrides(config, args)
    except Exception as exc:
        console.print(f"[red]Config error:[/red] {exc}")
        return 2

    repo_root = args.repo_root or Path.cwd()
    output_path = derive_output_path(config, repo_root=repo_root)
    reports_dir = derive_reports_dir(config, repo_root=repo_root)
    filename = derive_dataset_filename(config)

    console.print(f"[bold]Building[/bold] {filename}")
    console.print(f"  config:      {args.config}")
    console.print(f"  output:      {output_path}")
    console.print(f"  reports dir: {reports_dir}")
    console.print(f"  jobs:        {config.build.jobs}")
    console.print(f"  source:      {config.dataset_source}/{config.source_variant}")
    if config.limit_exams is not None:
        console.print(f"  limit_exams: {config.limit_exams}")

    if output_path.exists() and not config.build.overwrite:
        console.print(
            f"[red]Output already exists:[/red] {output_path}\n  Pass --overwrite to replace it."
        )
        return 2

    try:
        loader = get_loader(
            config.dataset_source,
            config.source_variant,
            limit_exams=config.limit_exams,
            ptbxl_label_mapping=config.ptbxl_label_mapping,
            packed_dir=args.packed_source,
        )
    except FileNotFoundError as exc:
        console.print(f"[red]Loader error:[/red] {exc}")
        return 2

    jobs = int(config.build.jobs)
    n_workers = joblib.cpu_count() if jobs == -1 else jobs
    previous_sigterm = signal.signal(signal.SIGTERM, lambda signum, _frame: sys.exit(128 + signum))
    context = None
    if n_workers == 1:
        pool = _InlinePool()
    else:
        context = multiprocessing.get_context("forkserver")
        context.set_forkserver_preload(["dataset.pipeline"])
        pool = ProcessPoolExecutor(max_workers=n_workers, mp_context=context)
    scratch = _scratch_root()

    console.print("Processing exams ...")
    started = time.monotonic()
    try:
        try:
            chunks = _exam_chunks(loader, config, pool.map)
            try:
                first_chunk = next(chunks)
            except StopIteration:
                console.print("[red]No exams found in source.[/red]")
                return 2
            label_names, label_taxonomy = validate_label_chunk(
                first_chunk[0].load(),
                chunk_context="initial source chunk",
            )
            total = len(cast("Sized", loader)) if hasattr(loader, "__len__") else None
        except LabelContractError as exc:
            console.print(f"[red]Label contract error:[/red] {exc}")
            return 2
        except FileNotFoundError as exc:
            console.print(f"[red]Loader error:[/red] {exc}")
            return 2

        with staged_artifact(output_path, overwrite=config.build.overwrite) as staged_path:
            with (
                BuildReport(
                    reports_dir,
                    config=config,
                    dataset_filename=filename,
                    hdf5_path=output_path,
                    write_summary_on_close=False,
                ) as rep,
                _BlockWriter(
                    _dataset_writer(staged_path, config, label_taxonomy, label_names), rep
                ) as block_writer,
            ):
                progress_cm = (
                    Progress(
                        TextColumn("[bold blue]{task.description}"),
                        BarColumn(),
                        TextColumn(
                            "{task.completed}/{task.total}"
                            if total is not None
                            else "{task.completed}"
                        ),
                        TimeElapsedColumn(),
                        TimeRemainingColumn(),
                        console=console,
                    )
                    if sys.stdout.isatty()
                    else nullcontext()
                )
                with progress_cm as progress:
                    advance = None
                    if progress is not None:
                        task = progress.add_task("Processing", total=total)
                        advance = lambda n: progress.advance(task, advance=n)  # noqa: E731
                    _run_blocks(
                        chain([first_chunk], chunks),
                        pool,
                        block_writer,
                        config,
                        label_names,
                        label_taxonomy,
                        scratch,
                        max_inflight=1 if n_workers == 1 else 2 * n_workers + 2,
                        advance=advance,
                    )
                n_graphs_written, n_nodes, n_edges = block_writer.close()
                exams_kept = block_writer.exams_kept
                exams_skipped = block_writer.exams_skipped
                rep.record_writer_totals(
                    n_graphs=n_graphs_written, n_nodes=n_nodes, n_edges=n_edges
                )

            if n_graphs_written == 0:
                console.print(
                    "[red]Build aborted:[/red] no valid graphs produced "
                    f"(see {reports_dir / 'skipped.jsonl'} for per-skip details)."
                )
                raise _BuildNotPublishError(1)

            try:
                validate_dataset(staged_path, workers=n_workers, per_graph=False)
            except ValueError as exc:
                console.print(f"[red]Build aborted:[/red] QA failed on staged output: {exc}")
                raise _BuildNotPublishError(1) from exc
        rep.write_summary()
    except _BuildNotPublishError as exc:
        return exc.return_code
    except GraphQAError as exc:
        console.print(f"[red]Build aborted:[/red] QA failed: {exc}")
        return 1
    except LabelContractError as exc:
        console.print(f"[red]Label contract error:[/red] {exc}")
        return 2
    except LeadOrderError as exc:
        console.print(f"[red]Lead order error:[/red] {exc}")
        return 2
    except FileExistsError:
        console.print(
            f"[red]Output already exists:[/red] {output_path}\n  Pass --overwrite to replace it."
        )
        return 2
    finally:
        if isinstance(pool, ProcessPoolExecutor):
            pool.shutdown(cancel_futures=True)
        shutil.rmtree(scratch, ignore_errors=True)
        signal.signal(signal.SIGTERM, previous_sigterm)

    elapsed = time.monotonic() - started
    summary = {
        "exams_kept": exams_kept,
        "exams_skipped": exams_skipped,
        "elapsed_sec": round(elapsed, 2),
    }
    console.print(
        f"[green]Done[/green] {summary['exams_kept']} kept / "
        f"{summary['exams_skipped']} skipped in {summary['elapsed_sec']}s"
    )
    console.print(f"  HDF5:        {output_path}")
    console.print(f"  report.json: {reports_dir / 'report.json'}")
    if (reports_dir / "skipped.jsonl").exists():
        console.print(f"  skipped:     {reports_dir / 'skipped.jsonl'}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
