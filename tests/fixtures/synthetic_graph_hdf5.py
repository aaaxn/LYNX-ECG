from __future__ import annotations

import tempfile
import zlib
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import batched
from pathlib import Path

import numpy as np

from cli.build import BLOCK_EXAMS, _BlockWriter, _dataset_writer, _LocalWriter
from config.models import DatasetConfig
from dataset.pipeline import encode_block, save_block
from dataset.records import ExamMetadata, PackedGraphBatch
from dataset.report import BuildReport
from dataset.schema import EDGE_INDEX_DTYPE, GRAPH_SCALAR_SPECS


@dataclass(frozen=True)
class GraphRecord:
    """One beat graph. ``edge_index`` holds graph-local indices with src < dst."""

    exam_id: str
    lead: int
    beat_index: int
    boundary_type: int
    start_sample: int
    end_sample: int
    r_peak_sample: int
    rpeak_polarity: int
    original_num_nodes: int

    node_x: np.ndarray
    node_t: np.ndarray
    node_original_sample: np.ndarray
    edge_index: np.ndarray

    @property
    def reduced_num_nodes(self) -> int:
        return int(self.node_x.shape[0])


def pack_graphs(graphs: Sequence[GraphRecord]) -> PackedGraphBatch:
    """Pack ``graphs`` in order into the layout that the build gives the writer."""
    return PackedGraphBatch(
        n_graphs=len(graphs),
        node_x=np.concatenate([np.asarray(g.node_x, dtype=np.float32) for g in graphs], axis=0),
        node_t=np.concatenate([np.asarray(g.node_t, dtype=np.float32).reshape(-1) for g in graphs]),
        node_original_sample=np.concatenate(
            [np.asarray(g.node_original_sample, dtype=np.int64).reshape(-1) for g in graphs]
        ),
        edge_index=np.concatenate(
            [np.asarray(g.edge_index).reshape(2, -1).astype(EDGE_INDEX_DTYPE) for g in graphs],
            axis=1,
        ),
        node_counts=np.array([g.reduced_num_nodes for g in graphs], dtype=np.int64),
        edge_counts=np.array([np.asarray(g.edge_index).shape[1] for g in graphs], dtype=np.int64),
        scalars={
            spec.name: np.array([getattr(g, str(spec.graph_field)) for g in graphs], spec.dtype)
            for spec in GRAPH_SCALAR_SPECS
        },
    )


def unpack_graphs(packed: PackedGraphBatch, *, exam_id: str) -> list[GraphRecord]:
    """Split a packed batch back into graphs, with ``edge_index`` as int64."""
    node_ptr = np.concatenate([[0], np.cumsum(packed.node_counts)])
    edge_ptr = np.concatenate([[0], np.cumsum(packed.edge_counts)])
    scalar_fields = [
        (spec.name, str(spec.graph_field))
        for spec in GRAPH_SCALAR_SPECS
        if spec.graph_field != "reduced_num_nodes"
    ]
    return [
        GraphRecord(
            exam_id=exam_id,
            node_x=packed.node_x[node_ptr[i] : node_ptr[i + 1]],
            node_t=packed.node_t[node_ptr[i] : node_ptr[i + 1]],
            node_original_sample=packed.node_original_sample[node_ptr[i] : node_ptr[i + 1]],
            edge_index=packed.edge_index[:, edge_ptr[i] : edge_ptr[i + 1]].astype(np.int64),
            **{field: int(packed.scalars[name][i]) for name, field in scalar_fields},
        )
        for i in range(packed.n_graphs)
    ]


def write_exams(
    path: Path,
    config: DatasetConfig,
    exams: Sequence[tuple[ExamMetadata, Sequence[GraphRecord]]],
) -> Path:
    """Write ``exams`` in order through the writer path of a one-worker build.

    As in ``cli.build``, each block of exams is saved by ``save_block``, then
    the block writer writes its tables, ``encode_block`` encodes its node and
    edge chunks, and the last partial chunks are written when the writer closes.
    The label names and taxonomy come from the first exam, as the build takes
    them from the first source chunk.
    """
    first = exams[0][0]
    with tempfile.TemporaryDirectory(prefix="ecg-fixture-") as scratch_dir:
        scratch = Path(scratch_dir)
        rep = BuildReport(
            scratch / "reports", config=config, dataset_filename=path.name, hdf5_path=path
        )
        writer = _dataset_writer(path, config, first.label_taxonomy, first.label_names)
        with rep, _LocalWriter(writer) as file_writer:
            block_writer = _BlockWriter(file_writer, rep)
            for index, block in enumerate(batched(exams, BLOCK_EXAMS)):
                out = save_block(
                    scratch / f"block{index:07d}",
                    [(metadata, pack_graphs(graphs)) for metadata, graphs in block],
                    label_names=first.label_names,
                    sampling_rate=int(config.effective_sampling_rate),
                    context=f"fixture block {index}",
                    skips=[],
                    counts=Counter(),
                    exams_skipped=0,
                    limb_residuals=np.zeros(len(block)),
                )
                carries = block_writer.tables(out, index, last_in_chunk=True)
                block_writer.chunks(
                    out, encode_block(out.directory, carries, config.build.compression)
                )
            block_writer.close()
    return path


PTBXL_LABEL_NAMES = ("NORM", "MI", "STTC", "CD", "HYP")
PTBXL_LABEL_TAXONOMY = "ptbxl_superclass_v1.0.3"


def tiny_dataset_config(*, graph_leads: tuple[int, ...] = (0, 1)) -> DatasetConfig:
    return DatasetConfig.model_validate(
        {
            "dataset_source": "ptbxl",
            "source_variant": "500hz",
            "sampling_rate": 500,
            "graph_leads": list(graph_leads),
            "node_features": ["amplitude", "t_norm_beat"],
            "node_reduction": {"method": "uniform", "uniform": {"target_nodes": 8}},
            "graph": {
                "type": "natural",
                "edge_attr_names": ["delta_t", "delta_y"],
                "temporal_edges": [],
                "include_edge_type": False,
            },
        }
    )


def make_beat_graph(
    *,
    exam_id: str,
    lead: int,
    beat_index: int,
    n_nodes: int = 8,
    sampling_rate: float = 500.0,
) -> GraphRecord:
    rng = np.random.default_rng(seed=zlib.crc32(f"{exam_id}:{lead}:{beat_index}".encode()))
    start = beat_index * 1000
    end = start + 700
    rpeak = start + 350
    sample_indices = np.linspace(start, end, n_nodes).round().astype(np.int64)
    sample_indices[0] = start
    sample_indices[-1] = end
    sample_indices = np.sort(np.unique(sample_indices))
    n_nodes = sample_indices.size
    node_t = ((sample_indices - start) / sampling_rate).astype(np.float32)
    amplitude = rng.standard_normal(n_nodes).astype(np.float32)
    t_norm = node_t / max(float(node_t[-1]), 1e-12)
    node_x = np.column_stack([amplitude, t_norm]).astype(np.float32)
    edges = [(i, i + 1) for i in range(n_nodes - 1)] + [(0, n_nodes - 1)]
    edge_arr = np.asarray(edges, dtype=np.int64)
    src = np.minimum(edge_arr[:, 0], edge_arr[:, 1])
    dst = np.maximum(edge_arr[:, 0], edge_arr[:, 1])
    edge_index = np.column_stack([src, dst]).T
    return GraphRecord(
        exam_id=exam_id,
        lead=lead,
        beat_index=beat_index,
        boundary_type=0,
        start_sample=start,
        end_sample=end,
        r_peak_sample=rpeak,
        rpeak_polarity=1,
        original_num_nodes=end - start + 1,
        node_x=node_x,
        node_t=node_t,
        node_original_sample=sample_indices.astype(np.int64),
        edge_index=edge_index,
    )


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
        exam_id=exam_id,
        patient_id=f"p_{exam_id}",
        strat_fold=int(fold),
        labels=labels,
        label_names=label_names,
        label_taxonomy=label_taxonomy,
        source_sampling_rate=source_sampling_rate,
    )


def write_current_hdf5(
    path: Path,
    *,
    n_exams: int,
    label_names: tuple[str, ...],
    sampling_rate: int = 500,
    target_nodes: int = 30,
) -> Path:
    config = DatasetConfig.model_validate(
        {
            "dataset_source": "ptbxl",
            "source_variant": f"{sampling_rate}hz",
            "sampling_rate": sampling_rate,
            "graph_leads": [0, 1],
            "node_features": ["amplitude", "t_norm_beat"],
            "node_reduction": {
                "method": "uniform",
                "uniform": {"target_nodes": target_nodes},
            },
        }
    )
    exams = []
    for exam_idx in range(n_exams):
        exam_id = f"T{exam_idx}"
        graphs = [
            make_beat_graph(
                exam_id=exam_id,
                lead=lead,
                beat_index=0,
                sampling_rate=float(sampling_rate),
            )
            for lead in (0, 1)
        ]
        metadata = make_exam_metadata(
            exam_id,
            exam_idx % len(label_names),
            exam_idx + 1,
            label_names=label_names,
            label_taxonomy="test",
            source_sampling_rate=sampling_rate,
        )
        exams.append((metadata, graphs))
    return write_exams(path, config, exams)


def build_tiny_hdf5(tmp_path: Path) -> str:
    out = tmp_path / "tiny.h5"
    fold_seq = [1, 9, 10]
    label_seq = [0, 1, 2]
    exam_ids = ["E001", "E002", "E003"]
    exams = []
    for exam_id, fold, lab in zip(exam_ids, fold_seq, label_seq, strict=True):
        graphs = [
            make_beat_graph(exam_id=exam_id, lead=lead, beat_index=beat)
            for lead in (0, 1)
            for beat in (0, 1, 2)
        ]
        metadata = make_exam_metadata(
            exam_id,
            lab,
            fold,
            label_names=PTBXL_LABEL_NAMES,
            label_taxonomy=PTBXL_LABEL_TAXONOMY,
        )
        exams.append((metadata, graphs))
    return str(write_exams(out, tiny_dataset_config(graph_leads=(0, 1)), exams))
