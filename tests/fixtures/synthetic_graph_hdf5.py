from __future__ import annotations

import tempfile
import zlib
from collections import Counter
from collections.abc import Sequence
from itertools import batched
from pathlib import Path

import numpy as np

from cli.build import BLOCK_EXAMS, _BlockWriter, _dataset_writer
from config.models import DatasetConfig
from dataset.nvg_int import nvg_time_int_count_batch
from dataset.pipeline import encode_block, save_compact_block
from dataset.records import CompactExamBatch, ExamMetadata
from dataset.report import BuildReport

PTBXL_LABEL_NAMES = ("NORM", "MI", "STTC", "CD", "HYP")
PTBXL_LABEL_TAXONOMY = "ptbxl_superclass_v1.0.3"


def tiny_dataset_config(
    *, graph_leads: tuple[int, ...] = (0, 1), sampling_rate: int = 500, target_nodes: int = 12
) -> DatasetConfig:
    return DatasetConfig.model_validate(
        {
            "dataset_source": "ptbxl",
            "source_variant": f"{sampling_rate}hz",
            "sampling_rate": sampling_rate,
            "graph_leads": list(graph_leads),
            "node_reduction": {
                "method": "vw_pip",
                "vw_pip": {"target_nodes": target_nodes, "pip_steps": 3, "metric": "l2"},
            },
            "rpeak_detection": {"method": "global_vcg", "post_r_fraction": 0.5},
        }
    )


def make_compact_exam(
    *,
    exam_id: str,
    n_leads: int = 2,
    n_beats: int = 3,
    n_nodes: int = 12,
    quant_scale: int = 256,
    lead_mask: int | None = None,
) -> CompactExamBatch:
    mask = ((1 << n_leads) - 1) if lead_mask is None else int(lead_mask)
    active = [pos for pos in range(n_leads) if mask & (1 << pos)]
    beat_start = np.array([b * 701 for b in range(n_beats)], dtype=np.uint32)
    beat_end, beat_rpeak = beat_start + 700, beat_start + 350

    t_parts, y_parts, counts = [], [], []
    for pos in active:
        for b in range(n_beats):
            rng = np.random.default_rng(zlib.crc32(f"{exam_id}:{pos}:{b}".encode()))
            t = np.linspace(0, 700, max(n_nodes - 1, 3)).round()
            t[0], t[-1] = 0, 700
            t = np.sort(np.unique(np.append(t, 350))).astype(np.uint16)
            y_q = np.clip(np.rint(rng.standard_normal(t.size) * quant_scale), -32767, 32767).astype(
                np.int16
            )
            t_parts.append(t)
            y_parts.append(y_q)
            counts.append(int(t.size))

    t_all, y_all = (
        np.concatenate(t_parts).astype(np.uint16),
        np.concatenate(y_parts).astype(np.int16),
    )
    graph_n_nodes = np.asarray(counts, dtype=np.uint16)
    node_ptr = np.concatenate([[0], np.cumsum(graph_n_nodes, dtype=np.int64)])
    n_edges = int(nvg_time_int_count_batch(t_all, y_all, node_ptr).sum())
    polarity = np.zeros((1, n_leads), dtype=np.int8)
    for pos in active:
        polarity[0, pos] = 1
    return CompactExamBatch(
        n_exams=1,
        exam_scale=np.array([1.0], dtype=np.float32),
        exam_lead_mask=np.array([mask], dtype=np.uint16),
        exam_lead_polarity=polarity,
        exam_n_edges=np.array([n_edges], dtype=np.uint32),
        beats_per_exam=np.array([n_beats], dtype=np.int64),
        graphs_per_exam=np.array([len(counts)], dtype=np.int64),
        nodes_per_exam=np.array([t_all.size], dtype=np.int64),
        beat_start=beat_start,
        beat_end=beat_end,
        beat_rpeak=beat_rpeak,
        graph_n_nodes=graph_n_nodes,
        node_t_sample=t_all,
        node_y_q=y_all,
    )


def write_exams(
    path: Path, config: DatasetConfig, exams: Sequence[tuple[ExamMetadata, CompactExamBatch]]
) -> Path:
    first = exams[0][0]
    with tempfile.TemporaryDirectory(prefix="ecg-fixture-") as scratch_dir:
        scratch = Path(scratch_dir)
        rep = BuildReport(
            scratch / "reports", config=config, dataset_filename=path.name, hdf5_path=path
        )
        writer = _dataset_writer(path, config, first.label_taxonomy, first.label_names)
        with rep, _BlockWriter(writer, rep) as bw:
            for idx, block in enumerate(batched(exams, BLOCK_EXAMS)):
                out = save_compact_block(
                    scratch / f"block{idx:07d}",
                    list(block),
                    label_names=first.label_names,
                    num_graph_leads=len(config.graph_leads),
                    context=f"fixture block {idx}",
                    skips=[],
                    counts=Counter(),
                    exams_skipped=0,
                    limb_residuals=np.zeros(len(block)),
                )
                carries = bw.tables(out, idx, last_in_chunk=True)
                bw.chunks(out, encode_block(out.directory, carries, config.build.compression))
            bw.close()
    return path


def make_exam_metadata(
    exam_id: str,
    label_index: int,
    fold: int,
    *,
    label_names: tuple[str, ...],
    label_taxonomy: str,
    source_sampling_rate: int = 500,
) -> ExamMetadata:
    labels = np.zeros(len(label_names), dtype=np.uint8)
    labels[label_index] = 1
    return ExamMetadata(
        exam_id,
        f"p_{exam_id}",
        int(fold),
        labels,
        label_names,
        label_taxonomy,
        source_sampling_rate,
    )


def write_current_hdf5(
    path: Path,
    *,
    n_exams: int,
    label_names: tuple[str, ...],
    sampling_rate: int = 500,
    target_nodes: int = 12,
    n_beats: int = 3,
    graph_leads: tuple[int, ...] = (0, 1),
) -> Path:
    cfg = tiny_dataset_config(
        graph_leads=graph_leads, sampling_rate=sampling_rate, target_nodes=target_nodes
    )
    exams = [
        (
            make_exam_metadata(
                f"T{i}",
                i % len(label_names),
                i + 1,
                label_names=label_names,
                label_taxonomy="test",
                source_sampling_rate=sampling_rate,
            ),
            make_compact_exam(
                exam_id=f"T{i}",
                n_leads=len(graph_leads),
                n_beats=n_beats,
                n_nodes=min(target_nodes, 12),
            ),
        )
        for i in range(n_exams)
    ]
    return write_exams(path, cfg, exams)


def build_tiny_hdf5(tmp_path: Path) -> str:
    exams = [
        (
            make_exam_metadata(
                eid, lab, fold, label_names=PTBXL_LABEL_NAMES, label_taxonomy=PTBXL_LABEL_TAXONOMY
            ),
            make_compact_exam(exam_id=eid, n_leads=2, n_beats=3, n_nodes=12),
        )
        for eid, fold, lab in (("E001", 1, 0), ("E002", 9, 1), ("E003", 10, 2))
    ]
    return str(write_exams(tmp_path / "tiny.h5", tiny_dataset_config(), exams))
