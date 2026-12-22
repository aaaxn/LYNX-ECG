"""Reads exams from a graph HDF5 and builds their node features and edges in batches."""

from __future__ import annotations

import os
from collections.abc import Sequence
from typing import Any

import h5py
import numpy as np
import torch
from numba import njit
from torch.utils.data import DataLoader, Dataset

from lynx_ecg.config.training import AugmentConfig, SubgraphRepresentationConfig, TrainPreset
from lynx_ecg.data.kernels import (
    FEATURE_AMPLITUDE,
    FEATURE_DT_CONSECUTIVE,
    FEATURE_T_NORM_BEAT,
)
from lynx_ecg.data.visibility import (
    decode_node_features,
    dual_visibility_edges,
    upper_visibility_edges,
)
from lynx_ecg.model.lynx import BEAT_FEATURE_NAMES
from lynx_ecg.training import ddp
from lynx_ecg.training.batch import ExamBatch
from lynx_ecg.training.graph_file import GraphFile
from lynx_ecg.training.sampling import epoch_sampler

_FEATURE_CODES = {
    "amplitude": FEATURE_AMPLITUDE,
    "t_norm_beat": FEATURE_T_NORM_BEAT,
    "dt_consecutive": FEATURE_DT_CONSECUTIVE,
}


@njit(cache=True)
def _beat_timing(
    peak: np.ndarray, start: np.ndarray, end: np.ndarray, fs: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Timing features of the beats of one exam, which all leads share, and the R peak times."""
    n = len(peak)
    features = np.zeros((n, len(BEAT_FEATURE_NAMES)), np.float32)
    offset, rpeak = np.empty(n, np.float32), np.empty(n, np.float32)
    for b in range(n):
        r, begin = peak[b] / fs, start[b] / fs
        previous = r - peak[b - 1] / fs if b else 0.0
        following = peak[b + 1] / fs - r if b + 1 < n else 0.0
        neighbors = int(previous > 0) + int(following > 0)
        offset[b], rpeak[b] = r - begin, r
        features[b, 0], features[b, 1] = previous, following
        features[b, 2] = end[b] / fs - begin + 1.0 / fs
        if neighbors == 2:
            features[b, 3] = np.log(following / previous)
        if neighbors:
            mean = (previous + following) / neighbors
            features[b, 4] = 60.0 / max(mean, 1e-3) / 100.0
        features[b, 5] = r / 10.0
        features[b, 6] = b == 0 and n > 1
        features[b, 7] = b == n - 1 and n > 1
        features[b, 8] = n == 1
        features[b, 10] = np.log(np.float64(end[b]) - np.float64(start[b]) + 1.0)
    return features, offset, rpeak


@njit(cache=True)
def _expand_beats(
    exams, graph_at, starts, graph_nodes, beat_ptr, masks, leads, polarity, beats, fs
):
    """Repeat the beats of each exam over its present leads, in lead order."""
    n = graph_at[-1]
    nodes, lead = np.empty(n, np.int32), np.empty(n, np.int16)
    position, span = np.empty(n, np.int16), np.empty(n, np.int64)
    features = np.empty((n, len(BEAT_FEATURE_NAMES)), np.float32)
    offset, rpeak = np.empty(n, np.float32), np.empty(n, np.float32)
    beat_start, beat_end, beat_rpeak = beats
    g = 0
    for k, exam in enumerate(exams):
        lo, hi = beat_ptr[exam], beat_ptr[exam + 1]
        start, end = beat_start[lo:hi], beat_end[lo:hi]
        timing, r_offset, r_time = _beat_timing(beat_rpeak[lo:hi], start, end, fs)
        nodes[g : graph_at[k + 1]] = graph_nodes[starts[k] : starts[k] + graph_at[k + 1] - g]
        for p in range(len(leads)):
            if not masks[k] & (1 << p):
                continue
            to = g + hi - lo
            lead[g:to], position[g:to] = leads[p], p
            for b in range(hi - lo):
                span[g + b] = np.int64(end[b]) - np.int64(start[b])
            features[g:to], offset[g:to], rpeak[g:to] = timing, r_offset, r_time
            features[g:to, 9] = polarity[exam, p]
            g = to
    return nodes, lead, position, span, features, offset, rpeak


@njit(cache=True)
def _times_are_valid(t: np.ndarray, ptr: np.ndarray, span: np.ndarray) -> bool:
    for g in range(len(span)):
        for i in range(ptr[g] + 1, ptr[g + 1]):
            if t[i] <= t[i - 1]:
                return False
        if t[ptr[g + 1] - 1] > span[g]:
            return False
    return True


def _chain_edges(graph_nodes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Each node to the next one, counted from the start of the beat, and the edges per beat."""
    counts = graph_nodes.astype(np.int64) - 1
    first = np.repeat(np.cumsum(counts) - counts, counts)
    source = (np.arange(first.size) - first).astype(np.int16)
    return np.stack([source, source + np.int16(1)]), counts


def _read_nodes(nodes: h5py.Dataset, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Read the ranges ``lo`` to ``hi``, with one read for each run of neighbors."""
    starts = np.r_[0, np.flatnonzero(hi[:-1] != lo[1:]) + 1]
    ends = np.r_[starts[1:], len(lo)] - 1
    return np.concatenate([nodes[lo[i] : hi[j]] for i, j in zip(starts, ends, strict=True)])


def _pointers(counts: np.ndarray) -> np.ndarray:
    return np.r_[0, np.cumsum(counts, dtype=np.int64)]


class ExamGraphDataset(Dataset):
    """Some exams of a graph file. Loaders ask for whole batches, never for one exam."""

    def __init__(
        self,
        file: GraphFile,
        exams: np.ndarray,
        representation: SubgraphRepresentationConfig,
        augment: AugmentConfig | None = None,
    ) -> None:
        if len(exams) == 0:
            raise ValueError(f"no exam of {file.path} is selected")
        self.file = file
        self.exams = np.asarray(exams, dtype=np.int64)
        self.representation = representation
        self.augment = augment
        self._rank = ddp.rank()
        self._pid: int | None = None
        self._h5: h5py.File | None = None

    def __len__(self) -> int:
        return len(self.exams)

    @property
    def labels(self) -> np.ndarray:
        return self.file.labels[self.exams]

    def _open(self) -> h5py.File:
        """Give each process its own file handle and random generator."""
        if self._h5 is None or self._pid != os.getpid():
            self._h5 = None  # An inherited handle must go first, or HDF5 reuses its state.
            self._h5 = h5py.File(self.file.path, "r", rdcc_nbytes=64 * 1024**2, rdcc_nslots=100_003)
            self._pid = os.getpid()
            self._rng = np.random.default_rng([torch.initial_seed(), self._rank])
        return self._h5

    def close(self) -> None:
        self._h5 = None

    def __getstate__(self) -> dict[str, Any]:
        return {**self.__dict__, "_h5": None, "_rng": None}

    def _drop_leads(self, masks: np.ndarray) -> np.ndarray:
        """Remove up to ``lead_dropout_max`` present leads from some exams, never the last one."""
        kept = masks.copy()
        if self.augment is None or self.augment.lead_dropout_p == 0:
            return kept
        lead_bits = 1 << np.argsort(self.file.graph_leads)
        for k, mask in enumerate(masks):
            present = lead_bits[(mask & lead_bits) != 0]
            if present.size < 2 or self._rng.random() >= self.augment.lead_dropout_p:
                continue
            count = int(self._rng.integers(1, self.augment.lead_dropout_max + 1))
            count = min(count, present.size - 1)
            kept[k] -= self._rng.choice(present, size=count, replace=False).sum()
        return kept

    def _change_amplitude(self, x: np.ndarray, exam_nodes: np.ndarray) -> None:
        if self.augment is None:
            return
        if self.augment.amplitude_scale is not None:
            scale = self._rng.uniform(*self.augment.amplitude_scale, size=exam_nodes.size)
            x[:, 0] *= np.repeat(scale.astype(np.float32), exam_nodes)
        if self.augment.amplitude_noise_std > 0:
            noise = self._rng.normal(0.0, self.augment.amplitude_noise_std, size=len(x))
            x[:, 0] += noise.astype(np.float32)

    def __getitems__(self, items: Sequence[int]) -> ExamBatch:
        file, h5 = self.file, self._open()
        exams = self.exams[np.asarray(items, dtype=np.int64)]
        node_lo, node_hi = file.node_ptr[exams], file.node_ptr[exams + 1]
        t = _read_nodes(h5["node_t_sample"], node_lo, node_hi)
        y = _read_nodes(h5["node_y_q"], node_lo, node_hi)
        graph_at = _pointers(file.graph_ptr[exams + 1] - file.graph_ptr[exams])
        masks = file.lead_mask[exams].astype(np.int64)
        nodes, lead, position, span, features, offset, rpeak = _expand_beats(
            exams,
            graph_at,
            file.graph_ptr[exams],
            file.graph_nodes,
            file.beat_ptr,
            masks,
            file.graph_leads,
            file.lead_polarity,
            (file.beat_start, file.beat_end, file.beat_rpeak),
            file.sampling_rate,
        )
        ptr = _pointers(nodes)
        if (ptr[graph_at] != _pointers(node_hi - node_lo)).any() or not _times_are_valid(
            t, ptr, span
        ):
            raise ValueError(f"{file.path}: bad node times in exams {file.exam_ids[exams][:5]}")

        graph_exam = np.repeat(np.arange(len(exams)), np.diff(graph_at))
        keep = (self._drop_leads(masks)[graph_exam] >> position & 1).astype(bool)
        if not keep.all():
            t, y = (values[np.repeat(keep, nodes)] for values in (t, y))
            nodes, lead, span, graph_exam = (v[keep] for v in (nodes, lead, span, graph_exam))
            features, offset, rpeak = features[keep], offset[keep], rpeak[keep]
            ptr = _pointers(nodes)
        x, node_t = decode_node_features(
            t,
            y,
            ptr,
            span,
            file.sampling_rate,
            file.amplitude_scale,
            np.array([_FEATURE_CODES[name] for name in file.fingerprint["node_feature_names"]]),
        )
        if self.representation.adjacency == "temporal_chain":
            edges, graph_edges = _chain_edges(nodes)
        elif self.representation.adjacency == "dual_visibility":
            edges, graph_edges = dual_visibility_edges(t, y, ptr)
        else:
            edges, graph_edges = upper_visibility_edges(t, y, ptr)
        exam_graphs = np.bincount(graph_exam, minlength=len(exams))
        self._change_amplitude(x, np.diff(ptr[_pointers(exam_graphs)]))
        arrays = {
            "x": x,
            "node_t": node_t,
            "node_rpeak_t": node_t - np.repeat(offset, nodes),
            "edges": edges,
            "graph_nodes": nodes,
            "graph_edges": graph_edges,
            "graph_lead": lead,
            "beat_feat": features,
            "beat_rpeak_t": rpeak,
            "exam_graphs": exam_graphs,
            "y": file.labels[exams].astype(np.float32),
        }
        return ExamBatch(
            **{name: torch.from_numpy(array) for name, array in arrays.items()},
            max_lead_beats=int((file.beat_ptr[exams + 1] - file.beat_ptr[exams]).max()),
            max_beat_nodes=int(nodes.max()),
            edge_attr_names=tuple(file.fingerprint["edge_attr_names"]),
            zero_edge_attr=self.representation.edge_attributes == "zero",
        )


def _as_loaded(batch: ExamBatch) -> ExamBatch:
    return batch


def exam_loader(
    dataset: ExamGraphDataset, device: torch.device, *, num_workers: int, **options: Any
) -> DataLoader:
    if num_workers:
        options = {"persistent_workers": True, "prefetch_factor": 4, **options}
    return DataLoader(
        dataset,
        collate_fn=_as_loaded,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        **options,
    )


def training_loader(
    dataset: ExamGraphDataset, preset: TrainPreset, device: torch.device
) -> DataLoader:
    """Batches of the share of this rank, in an order that ``sampler.set_epoch`` changes."""
    optim = preset.optim
    sampler = epoch_sampler(
        dataset.labels, preset.sampling, seed=optim.seed, block=optim.shuffle_block_exams
    )
    return exam_loader(
        dataset,
        device,
        num_workers=optim.num_workers,
        batch_size=optim.batch_size,
        sampler=sampler,
    )


def evaluation_loader(
    dataset: ExamGraphDataset, preset: TrainPreset, device: torch.device
) -> DataLoader:
    """Every exam once over all ranks, in file order."""
    return exam_loader(
        dataset,
        device,
        num_workers=preset.optim.num_workers,
        batch_size=preset.optim.eval_batch_size or preset.optim.batch_size,
        sampler=range(ddp.rank(), len(dataset), ddp.world_size()),
    )
