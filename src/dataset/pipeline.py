from __future__ import annotations

import mmap
import shutil
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from config.models import DatasetConfig
from dataset.builder import process_exam
from dataset.hdf5_writer import (
    BULK_CHUNK_ROWS,
    BULK_DATASETS,
    COMPACT_V2_BULK_DATASETS,
    encode_chunks,
)
from dataset.labels import LabelContractError, validate_label_definition, validate_label_vector
from dataset.limb_leads import limb_lead_residual
from dataset.loaders import ExamSample
from dataset.qa import GraphQAError, compact_block_violation, graph_violation
from dataset.qc import SkipEvent
from dataset.records import (
    CompactExamBatch,
    ExamMetadata,
    PackedGraphBatch,
    concat_compact,
    concat_packed,
)
from dataset.report import exam_counts
from dataset.schema import GRAPH_SCALAR_SPECS


@dataclass(frozen=True)
class SampleBlock:
    samples: tuple[ExamSample, ...]

    def __len__(self) -> int:
        return len(self.samples)

    def load(self) -> list[ExamSample]:
        return list(self.samples)


@dataclass(frozen=True)
class BlockOutput:
    directory: Path
    exam_ids: list[str]
    patient_ids: list[str]
    strat_folds: np.ndarray
    labels: np.ndarray
    source_rates: np.ndarray
    graphs_per_exam: np.ndarray
    rows: dict[str, int]
    skips: list[SkipEvent]
    counts: Counter[str]
    exams_kept: int
    exams_skipped: int
    limb_residuals: np.ndarray
    compact: bool = False
    beats_per_exam: np.ndarray | None = None
    nodes_per_exam: np.ndarray | None = None
    exam_scale: np.ndarray | None = None
    exam_lead_mask: np.ndarray | None = None
    exam_lead_polarity: np.ndarray | None = None
    exam_n_edges: np.ndarray | None = None


def validate_label_chunk(
    samples: Sequence[ExamSample],
    *,
    expected_names: tuple[str, ...] | None = None,
    expected_taxonomy: str | None = None,
    chunk_context: str,
) -> tuple[tuple[str, ...], str]:
    if not samples:
        raise LabelContractError(f"{chunk_context}: loader yielded an empty exam chunk")

    if expected_names is None:
        contract_names, contract_taxonomy = validate_label_definition(
            samples[0].label_names,
            samples[0].label_taxonomy,
            context=f"{chunk_context} exam {samples[0].exam_id}",
        )
    else:
        if expected_taxonomy is None:
            raise LabelContractError(f"{chunk_context}: expected taxonomy is missing")
        contract_names = expected_names
        contract_taxonomy = expected_taxonomy

    for sample in samples:
        context = f"{chunk_context} exam {sample.exam_id}"
        names, _taxonomy = validate_label_definition(
            sample.label_names,
            sample.label_taxonomy,
            context=context,
            expected_names=contract_names,
            expected_taxonomy=contract_taxonomy,
        )
        validate_label_vector(
            sample.labels,
            num_classes=len(names),
            context=f"{context} labels",
        )
    return contract_names, contract_taxonomy


def process_block(
    block,
    config: DatasetConfig,
    label_names: tuple[str, ...],
    label_taxonomy: str,
    directory: Path,
    context: str,
) -> BlockOutput:
    samples = block.load()
    validate_label_chunk(
        samples,
        expected_names=label_names,
        expected_taxonomy=label_taxonomy,
        chunk_context=context,
    )
    residuals = np.array([limb_lead_residual(s.signal) for s in samples], dtype=np.float64)
    counts: Counter[str] = Counter()
    skips: list[SkipEvent] = []
    if config.is_compact_v2:
        kept_compact: list[tuple[ExamMetadata, CompactExamBatch]] = []
        for sample in samples:
            result = process_exam(sample, config)
            skips.extend(result.all_skips())
            counts.update(exam_counts(result))
            if result.success and result.metadata is not None and result.compact is not None:
                kept_compact.append((result.metadata, result.compact))
        return save_compact_block(
            directory,
            kept_compact,
            label_names=label_names,
            num_graph_leads=len(config.graph_leads),
            context=context,
            skips=skips,
            counts=counts,
            exams_skipped=len(samples) - len(kept_compact),
            limb_residuals=residuals,
        )
    kept = []
    for sample in samples:
        result = process_exam(sample, config)
        skips.extend(result.all_skips())
        counts.update(exam_counts(result))
        if result.success and result.metadata is not None and result.packed is not None:
            kept.append((result.metadata, result.packed))
    return save_block(
        directory,
        kept,
        label_names=label_names,
        sampling_rate=int(config.effective_sampling_rate),
        context=context,
        skips=skips,
        counts=counts,
        exams_skipped=len(samples) - len(kept),
        limb_residuals=residuals,
    )


def save_compact_block(
    directory: Path,
    kept: list[tuple[ExamMetadata, CompactExamBatch]],
    *,
    label_names: tuple[str, ...],
    num_graph_leads: int,
    context: str,
    skips: list[SkipEvent],
    counts: Counter[str],
    exams_skipped: int,
    limb_residuals: np.ndarray,
) -> BlockOutput:
    """Validate and stage compact_nodes_v2 arrays of one block for the writer."""
    directory.mkdir(parents=True, exist_ok=False)
    rows = {name: 0 for name in COMPACT_V2_BULK_DATASETS}
    if kept:
        merged = concat_compact([batch for _meta, batch in kept])
        violation = compact_block_violation(
            beats_per_exam=merged.beats_per_exam,
            graphs_per_exam=merged.graphs_per_exam,
            nodes_per_exam=merged.nodes_per_exam,
            exam_scale=merged.exam_scale,
            exam_lead_mask=merged.exam_lead_mask,
            exam_lead_polarity=merged.exam_lead_polarity,
            exam_n_edges=merged.exam_n_edges,
            beat_start=merged.beat_start,
            beat_end=merged.beat_end,
            beat_rpeak=merged.beat_rpeak,
            graph_n_nodes=merged.graph_n_nodes,
            node_t_sample=merged.node_t_sample,
            node_y_q=merged.node_y_q,
            num_graph_leads=num_graph_leads,
        )
        if violation is not None:
            exam_pos, message = violation
            exam_id = kept[exam_pos][0].exam_id if exam_pos < len(kept) else "?"
            raise GraphQAError(f"{context}: exam {exam_id}: {message}")
        arrays = {
            "beat_start": merged.beat_start,
            "beat_end": merged.beat_end,
            "beat_rpeak": merged.beat_rpeak,
            "graph_n_nodes": merged.graph_n_nodes,
            "node_t_sample": merged.node_t_sample,
            "node_y_q": merged.node_y_q,
        }
        for name, values in arrays.items():
            np.save(directory / f"{name}.npy", np.ascontiguousarray(values))
        rows = {
            name: int(arrays[name].shape[axis]) for name, axis in COMPACT_V2_BULK_DATASETS.items()
        }
        beats_per_exam = merged.beats_per_exam
        graphs_per_exam = merged.graphs_per_exam
        nodes_per_exam = merged.nodes_per_exam
        exam_scale = merged.exam_scale
        exam_lead_mask = merged.exam_lead_mask
        exam_lead_polarity = merged.exam_lead_polarity
        exam_n_edges = merged.exam_n_edges
    else:
        beats_per_exam = np.empty(0, dtype=np.int64)
        graphs_per_exam = np.empty(0, dtype=np.int64)
        nodes_per_exam = np.empty(0, dtype=np.int64)
        exam_scale = np.empty(0, dtype=np.float32)
        exam_lead_mask = np.empty(0, dtype=np.uint16)
        exam_lead_polarity = np.empty((0, num_graph_leads), dtype=np.int8)
        exam_n_edges = np.empty(0, dtype=np.uint32)
    metas = [meta for meta, _batch in kept]
    return BlockOutput(
        directory=directory,
        exam_ids=[m.exam_id for m in metas],
        patient_ids=[m.patient_id for m in metas],
        strat_folds=np.array([m.strat_fold for m in metas], dtype=np.int8),
        labels=np.array([m.labels for m in metas], dtype=np.uint8).reshape(
            len(metas), len(label_names)
        ),
        source_rates=np.array([m.source_sampling_rate for m in metas], dtype=np.int16),
        graphs_per_exam=graphs_per_exam,
        rows=rows,
        skips=skips,
        counts=counts,
        exams_kept=len(kept),
        exams_skipped=exams_skipped,
        limb_residuals=limb_residuals,
        compact=True,
        beats_per_exam=beats_per_exam,
        nodes_per_exam=nodes_per_exam,
        exam_scale=exam_scale,
        exam_lead_mask=exam_lead_mask,
        exam_lead_polarity=exam_lead_polarity,
        exam_n_edges=exam_n_edges,
    )


def save_block(
    directory: Path,
    kept: list[tuple[ExamMetadata, PackedGraphBatch]],
    *,
    label_names: tuple[str, ...],
    sampling_rate: int,
    context: str,
    skips: list[SkipEvent],
    counts: Counter[str],
    exams_skipped: int,
    limb_residuals: np.ndarray,
) -> BlockOutput:
    """Check the graphs of the kept exams and save them in ``directory`` for the writer."""
    directory.mkdir(parents=True, exist_ok=False)
    rows = {name: 0 for name in BULK_DATASETS}
    if kept:
        merged = concat_packed([packed for _meta, packed in kept])
        arrays = {
            "node_x": merged.node_x,
            "node_t": merged.node_t,
            "node_original_sample": merged.node_original_sample,
            "edge_index": merged.edge_index,
            "node_counts": merged.node_counts,
            "edge_counts": merged.edge_counts,
            **{spec.name: merged.scalars[spec.name] for spec in GRAPH_SCALAR_SPECS},
        }
        violation = graph_violation(
            node_counts=merged.node_counts,
            edge_counts=merged.edge_counts,
            reduced_num_nodes=merged.scalars["graph_reduced_num_nodes"],
            start_sample=merged.scalars["graph_start_sample"],
            node_original_sample=merged.node_original_sample,
            node_t=merged.node_t,
            node_x=merged.node_x,
            edge_index=merged.edge_index,
            sampling_rate=sampling_rate,
        )
        if violation is not None:
            graph, message = violation
            owner = np.repeat(
                [meta.exam_id for meta, _packed in kept], [p.n_graphs for _m, p in kept]
            )
            raise GraphQAError(f"{context}: exam {owner[graph]}: {message}")
        for name, values in arrays.items():
            np.save(directory / f"{name}.npy", np.ascontiguousarray(values))
        rows = {name: int(arrays[name].shape[axis]) for name, axis in BULK_DATASETS.items()}
    metas = [meta for meta, _packed in kept]
    return BlockOutput(
        directory=directory,
        exam_ids=[m.exam_id for m in metas],
        patient_ids=[m.patient_id for m in metas],
        strat_folds=np.array([m.strat_fold for m in metas], dtype=np.int8),
        labels=np.array([m.labels for m in metas], dtype=np.uint8).reshape(
            len(metas), len(label_names)
        ),
        source_rates=np.array([m.source_sampling_rate for m in metas], dtype=np.int16),
        graphs_per_exam=np.array([p.n_graphs for _m, p in kept], dtype=np.int64),
        rows=rows,
        skips=skips,
        counts=counts,
        exams_kept=len(kept),
        exams_skipped=exams_skipped,
        limb_residuals=limb_residuals,
    )


def place_block(
    path: Path, directory: Path, placements: dict[str, tuple[np.ndarray, np.ndarray]]
) -> None:
    """Copy a block's encoded chunks into the output file, then delete the block.

    ``placements`` maps each node and edge dataset to the file offsets that the
    writer gave its chunks and the chunk sizes.
    """
    with path.open("r+b") as file:
        for name, (offsets, sizes) in placements.items():
            if not sizes.size:
                continue
            payloads = np.memmap(directory / f"{name}.chunks", dtype=np.uint8, mode="r")
            lo = int(offsets.min()) // mmap.ALLOCATIONGRANULARITY * mmap.ALLOCATIONGRANULARITY
            hi = int((offsets + sizes).max())
            with mmap.mmap(file.fileno(), hi - lo, offset=lo) as mapped:
                target = np.frombuffer(mapped, dtype=np.uint8)
                pos = 0
                for offset, size in zip((offsets - lo).tolist(), sizes.tolist(), strict=True):
                    target[offset : offset + size] = payloads[pos : pos + size]
                    pos += size
                del target
            del payloads
    shutil.rmtree(directory)


def load_block_array(directory: Path, name: str) -> np.ndarray:
    return np.load(directory / f"{name}.npy", mmap_mode="r")


def encode_block(
    directory: Path,
    carries: dict[str, np.ndarray],
    compression: str,
    bulk_datasets: dict[str, int] | None = None,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    encoded = {}
    columns = BULK_DATASETS if bulk_datasets is None else bulk_datasets
    for name, axis in columns.items():
        carry = carries[name]
        path = directory / f"{name}.npy"
        rows = (
            np.load(path, mmap_mode="r")
            if path.exists()
            else carry[:0]
            if axis == 0
            else carry[:, :0]
        )
        data = np.concatenate([carry, rows], axis=axis)
        n_full = (data.shape[axis] // BULK_CHUNK_ROWS) * BULK_CHUNK_ROWS
        full = data[:n_full] if axis == 0 else data[:, :n_full]
        payloads, sizes, masks = encode_chunks(full, axis=axis, compression=compression)
        (directory / f"{name}.chunks").write_bytes(payloads)
        encoded[name] = (sizes, masks)
        del rows, data, full
        path.unlink(missing_ok=True)
    return encoded
