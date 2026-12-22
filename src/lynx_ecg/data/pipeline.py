"""Block processing and full dataset build orchestration."""

from __future__ import annotations

import multiprocessing
import signal
import sys
import time
from collections import Counter, deque
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import Future, ProcessPoolExecutor
from dataclasses import fields
from itertools import batched, chain
from pathlib import Path
from typing import cast

import joblib
import numpy as np

from lynx_ecg.config.dataset import DatasetConfig
from lynx_ecg.data import __version__
from lynx_ecg.data.exam import process_exam
from lynx_ecg.data.filename import derive_dataset_filename, derive_output_path, derive_reports_dir
from lynx_ecg.data.hdf5_writer import DatasetWriter
from lynx_ecg.data.labels import validate_label_definition
from lynx_ecg.data.limb_leads import check_limb_lead_residuals, limb_lead_residual
from lynx_ecg.data.qa import GraphQAError, exam_batch_violation, validate_dataset
from lynx_ecg.data.records import ExamMetadata, GraphExamBatch, SkipEvent, concat_exam_batches
from lynx_ecg.data.report import BuildReport, exam_counts
from lynx_ecg.data.sources import get_loader
from lynx_ecg.files import staged_artifact

BLOCK_EXAMS = 256
_TABLE_FIELDS = tuple(f.name for f in fields(GraphExamBatch) if not f.name.endswith("_per_exam"))


class BuildAbortError(RuntimeError):
    def __init__(self, message: str, *, exit_code: int = 1) -> None:
        super().__init__(message)
        self.exit_code = exit_code


def pack_exam_block(
    kept: Sequence[tuple[ExamMetadata, GraphExamBatch]],
    *,
    label_names: tuple[str, ...],
    num_graph_leads: int,
    context: str,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Validate and pack kept exams into writer-ready table and pointer-count dicts."""
    if not kept:
        return {}, {}
    merged = concat_exam_batches([batch for _, batch in kept])
    if (violation := exam_batch_violation(merged, num_graph_leads)) is not None:
        pos, msg = violation
        eid = kept[pos][0].exam_id if pos < len(kept) else "?"
        raise GraphQAError(f"{context}: exam {eid}: {msg}")
    metas = [meta for meta, _ in kept]
    labels = np.array([m.labels for m in metas], np.uint8).reshape(len(metas), len(label_names))
    tables: dict[str, np.ndarray] = {
        "exam_id": np.asarray([m.exam_id for m in metas], dtype=object),
        "exam_patient_id": np.asarray([m.patient_id for m in metas], dtype=object),
        "exam_strat_fold": np.array([m.strat_fold for m in metas], dtype=np.int8),
        "exam_labels": labels,
        "exam_source_sampling_rate": np.array([m.source_sampling_rate for m in metas], np.int16),
        **{name: getattr(merged, name) for name in _TABLE_FIELDS},
    }
    ptrs = {k: getattr(merged, f"{k}s_per_exam") for k in ("beat", "graph", "node")}
    return tables, ptrs


def process_block(
    block, config: DatasetConfig, label_names: tuple[str, ...], label_taxonomy: str, context: str
) -> tuple:
    samples = block.load() if hasattr(block, "load") else block
    if not samples:
        raise ValueError(f"{context}: empty exam block")
    residuals = np.array([limb_lead_residual(s.signal) for s in samples], dtype=np.float64)
    counts: Counter[str] = Counter()
    skips: list[SkipEvent] = []
    kept: list[tuple[ExamMetadata, GraphExamBatch]] = []
    for sample in samples:
        if tuple(sample.label_names) != label_names or sample.label_taxonomy != label_taxonomy:
            raise ValueError(f"{context} exam {sample.exam_id}: label definition mismatch")
        res = process_exam(sample, config)
        skips.extend(res.skips)
        counts.update(exam_counts(res))
        if res.success and res.metadata is not None and res.batch is not None:
            kept.append((res.metadata, res.batch))
    tables, ptrs = pack_exam_block(
        kept, label_names=label_names, num_graph_leads=len(config.graph_leads), context=context
    )
    return tables, ptrs, skips, counts, residuals


def _exam_sort_key(exam_id: str) -> tuple[int, object]:
    return (0, int(exam_id)) if exam_id.isdecimal() else (1, exam_id)


class _InlinePool:
    def submit(self, fn: Callable, *args) -> Future:
        f: Future = Future()
        f.set_result(fn(*args))
        return f

    def map(self, fn: Callable, *iterables):
        return map(fn, *iterables)


def _exam_chunks(
    loader, config: DatasetConfig, map_fn: Callable
) -> tuple[int | None, Iterator[list]]:
    """The number of exams, if known before reading them, and the source chunks in blocks."""
    size, by_id = config.build.chunk_size, config.build.sort_output
    if not hasattr(loader, "scan"):
        chunks = batched(loader, size)
        if by_id:
            chunks = (sorted(chunk, key=lambda s: _exam_sort_key(s.exam_id)) for chunk in chunks)
        return None, ([list(block) for block in batched(chunk, BLOCK_EXAMS)] for chunk in chunks)
    whole = loader.scan(map_fn)
    rows = batched(range(len(whole)), size)
    if by_id:
        rows = (sorted(r, key=lambda i: _exam_sort_key(str(whole.exam_ids[i]))) for r in rows)
    return len(whole), ([whole.take(block) for block in batched(r, BLOCK_EXAMS)] for r in rows)


def _result(job: tuple[int, bool, int, Future]) -> tuple[int, bool, int, tuple]:
    chunk, is_last, num_exams, future = job
    return chunk, is_last, num_exams, future.result()


def _processed_blocks(
    submit: Callable[[list, str], Future], chunks: Iterable[list], max_inflight: int
) -> Iterator[tuple[int, bool, int, tuple]]:
    """The results in source order: chunk, whether its last block, number of exams, result."""
    inflight: deque[tuple[int, bool, int, Future]] = deque()
    for chunk, blocks in enumerate(chunks):
        for i, block in enumerate(blocks):
            if len(inflight) == max_inflight:
                yield _result(inflight.popleft())
            future = submit(block, f"source chunk {chunk}")
            inflight.append((chunk, i == len(blocks) - 1, len(block), future))
    while inflight:
        yield _result(inflight.popleft())


def build_dataset(
    config: DatasetConfig,
    *,
    repo_root: Path,
    packed_source: Path | None = None,
    progress_factory: Callable[[int | None], object] | None = None,
) -> tuple[int, int, float]:
    """Build a LYNX-ECG HDF5 dataset and return ``(exams_kept, exams_skipped, elapsed_sec)``."""
    output_path = derive_output_path(config, repo_root=repo_root)
    reports_dir = derive_reports_dir(config, repo_root=repo_root)
    if output_path.exists() and not config.build.overwrite:
        raise FileExistsError(f"{output_path} already exists, pass --overwrite to replace it")

    loader = get_loader(
        config.dataset_source,
        config.source_variant,
        limit_exams=config.limit_exams,
        ptbxl_label_mapping=config.ptbxl_label_mapping,
        packed_dir=packed_source,
    )
    n_workers = joblib.cpu_count() if config.build.jobs == -1 else config.build.jobs
    prev_sigterm = signal.signal(signal.SIGTERM, lambda sig, _f: sys.exit(128 + sig))
    if n_workers == 1:
        pool: _InlinePool | ProcessPoolExecutor = _InlinePool()
    else:
        ctx = multiprocessing.get_context("forkserver")
        ctx.set_forkserver_preload(["lynx_ecg.data.pipeline"])
        pool = ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx)
    started = time.monotonic()

    try:
        total, chunks = _exam_chunks(loader, config, pool.map)
        first_chunk = next(chunks, None)
        if not first_chunk or not first_chunk[0]:
            raise BuildAbortError("No exams found in source.", exit_code=2)
        blk0 = first_chunk[0]
        s0 = blk0.take([0]).load()[0] if hasattr(blk0, "take") else blk0[0]
        names, tax = validate_label_definition(
            s0.label_names, s0.label_taxonomy, context=s0.exam_id
        )
        advance = cast(
            "Callable[[int], None] | None", progress_factory(total) if progress_factory else None
        )

        with staged_artifact(output_path, overwrite=config.build.overwrite) as staged:
            rep = BuildReport(
                reports_dir,
                config=config,
                dataset_filename=derive_dataset_filename(config),
                hdf5_path=output_path,
            )
            writer = DatasetWriter(
                staged,
                config=config,
                label_taxonomy=tax,
                label_names=names,
                created_by_version=__version__,
                overwrite=True,
            )
            blocks = _processed_blocks(
                lambda block, name: pool.submit(process_block, block, config, names, tax, name),
                chain([first_chunk], chunks),
                max_inflight=1 if n_workers == 1 else 2 * n_workers + 2,
            )
            residuals: list[np.ndarray] = []
            with rep:
                with writer:
                    for chunk, is_last, num_exams, result in blocks:
                        tables, ptrs, skips, counts, block_residuals = result
                        rep.append_skips(skips)
                        rep.counts.update(counts)
                        residuals.append(block_residuals)
                        if is_last:
                            check_limb_lead_residuals(
                                np.concatenate(residuals), context=f"chunk {chunk}"
                            )
                            residuals = []
                        if tables:
                            writer.append(tables, ptrs)
                        if advance is not None:
                            advance(num_exams)
                rep.counts.update(
                    n_graphs_written=writer.n_graphs,
                    n_nodes_written=writer.n_nodes,
                    n_edges_written=writer.n_edges,
                )
            if writer.n_graphs == 0:
                raise BuildAbortError(f"no valid graphs produced (see {rep.skipped_path})")
            try:
                validate_dataset(staged, workers=n_workers, per_graph=False)
            except ValueError as exc:
                raise BuildAbortError(f"QA failed on staged output: {exc}") from exc
        rep.write_summary()
    finally:
        if isinstance(pool, ProcessPoolExecutor):
            pool.shutdown(cancel_futures=True)
        signal.signal(signal.SIGTERM, prev_sigterm)

    elapsed = round(time.monotonic() - started, 2)
    return int(rep.counts["n_exams_kept"]), int(rep.counts["n_exams_skipped"]), elapsed
