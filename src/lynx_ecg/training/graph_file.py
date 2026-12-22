"""The metadata and index arrays of one graph HDF5, read once and shared by its datasets."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from lynx_ecg.config.training import ModelConfig
from lynx_ecg.data.reduction import MAX_GRAPH_NODES
from lynx_ecg.data.schema import STORAGE_FORMAT, require_dataset_contract


@dataclass(frozen=True)
class GraphFile:
    """Everything of the HDF5 except the nodes, which stay on disk."""

    path: Path
    fingerprint: dict[str, Any]
    exam_ids: np.ndarray
    patient_ids: np.ndarray | None
    labels: np.ndarray
    graph_leads: np.ndarray
    amplitude_scale: float
    beat_ptr: np.ndarray
    graph_ptr: np.ndarray
    node_ptr: np.ndarray
    lead_mask: np.ndarray
    lead_polarity: np.ndarray
    visible_edges: np.ndarray
    beat_start: np.ndarray
    beat_end: np.ndarray
    beat_rpeak: np.ndarray
    graph_nodes: np.ndarray

    @classmethod
    def read(cls, path: Path | str) -> GraphFile:
        path = Path(path)
        with h5py.File(path, "r") as h5:
            config = require_dataset_contract(h5, path)
            leads = [int(lead) for lead in h5.attrs["graph_leads"]]
            class_names = [str(name) for name in h5.attrs["exam_label_names"]]
            normalization = config.amplitude_normalization
            graph_nodes = h5["graph_n_nodes"][:]
            low, high = int(graph_nodes.min()), int(graph_nodes.max())
            if low < 2 or high > MAX_GRAPH_NODES:
                raise ValueError(
                    f"{path}: a beat has {low} to {high} nodes, not 2 to {MAX_GRAPH_NODES}"
                )
            file = cls(
                path=path,
                fingerprint={
                    "num_classes": len(class_names),
                    "num_leads": max(leads) + 1,
                    "class_names": class_names,
                    "sampling_rate": config.effective_sampling_rate,
                    "node_feature_names": list(config.node_features),
                    "edge_attr_names": list(config.graph.edge_attr_names),
                    "amplitude_normalization": normalization and normalization.method,
                    "graph_type": config.graph.type,
                    "graph_x_axis": config.graph.x_axis,
                    "node_reduction": {
                        "method": config.node_reduction.method,
                        **config.node_reduction.vw_pip.model_dump(),
                    },
                    "compact_v2_spec": {
                        "storage_format": STORAGE_FORMAT,
                        "amplitude_quant_scale": config.graph.amplitude_quant_scale,
                        "rpeak_detection_method": config.rpeak_detection.method,
                        "post_r_fraction": config.rpeak_detection.post_r_fraction,
                        "graph_leads": leads,
                    },
                },
                exam_ids=np.asarray(h5["exam_id"].asstr()[:], dtype=str),
                patient_ids=h5["exam_patient_id"].asstr()[:] if "exam_patient_id" in h5 else None,
                labels=h5["exam_labels"][:],
                graph_leads=np.asarray(leads, dtype=np.int16),
                amplitude_scale=float(config.graph.amplitude_quant_scale),
                beat_ptr=h5["exam_beat_ptr"][:],
                graph_ptr=h5["exam_graph_ptr"][:],
                node_ptr=h5["exam_node_ptr"][:],
                lead_mask=h5["exam_lead_mask"][:],
                lead_polarity=h5["exam_lead_polarity"][:],
                visible_edges=h5["exam_n_edges"][:].astype(np.int64),
                beat_start=h5["beat_start"][:],
                beat_end=h5["beat_end"][:],
                beat_rpeak=h5["beat_rpeak"][:],
                graph_nodes=graph_nodes.astype(np.uint8 if high <= 255 else np.uint16),
            )
            leads_per_exam = np.bitwise_count(file.lead_mask & ((1 << len(leads)) - 1))
        if (np.diff(file.beat_ptr) < 1).any() or (np.diff(file.node_ptr) < 1).any():
            raise ValueError(f"{path}: an exam has no beats or no nodes")
        if (np.diff(file.graph_ptr) != leads_per_exam * np.diff(file.beat_ptr)).any():
            raise ValueError(f"{path}: an exam does not have one graph per present lead and beat")
        return file

    @property
    def class_names(self) -> list[str]:
        return self.fingerprint["class_names"]

    @property
    def num_leads(self) -> int:
        return self.fingerprint["num_leads"]

    @property
    def sampling_rate(self) -> int:
        return self.fingerprint["sampling_rate"]

    @cached_property
    def by_id(self) -> np.ndarray:
        """Exam positions in ID order, shorter IDs first, so that numbers sort as numbers."""
        return np.lexsort((self.exam_ids, np.char.str_len(self.exam_ids)))

    @cached_property
    def exam_ids_sha256(self) -> str:
        """Identity of the set of exams, whatever their order in the file."""
        return hashlib.sha256("\n".join(self.exam_ids[self.by_id]).encode()).hexdigest()

    @property
    def num_exams(self) -> int:
        return len(self.exam_ids)

    @property
    def num_graphs(self) -> int:
        return len(self.graph_nodes)

    def edges_per_exam(self, adjacency: str) -> np.ndarray:
        """Chain edges, or the upper visibility edges that the build counted."""
        if adjacency != "temporal_chain":
            return self.visible_edges
        nodes = np.add.reduceat(self.graph_nodes, self.graph_ptr[:-1], dtype=np.int64)
        return nodes - np.diff(self.graph_ptr)

    def require_same_data(self, fingerprint: dict[str, Any], source: str) -> None:
        """Fail unless this file was built like the data behind ``fingerprint``."""
        differences = {
            name: (fingerprint.get(name), value)
            for name, value in self.fingerprint.items()
            if fingerprint.get(name) != value
        }
        if differences:
            raise ValueError(f"{self.path} does not match {source}: {differences}")

    def require_model_inputs(self, model: ModelConfig) -> None:
        nodes, edges = self.fingerprint["node_feature_names"], self.fingerprint["edge_attr_names"]
        if (model.in_channels, model.edge_dim) != (len(nodes), len(edges)):
            raise ValueError(
                f"model.in_channels={model.in_channels} and model.edge_dim={model.edge_dim} do "
                f"not match the node features {nodes} and edge attributes {edges} of {self.path}"
            )
