"""Build report aggregator and writers for ``report.json`` + ``skipped.jsonl``."""

from __future__ import annotations

import datetime
import json
from collections import Counter
from pathlib import Path
from typing import Any, TextIO

from config.models import DatasetConfig
from dataset.qc import SkipEvent
from dataset.records import ExamResult

_EXAM_COUNT_FIELDS = (
    "n_exams_seen",
    "n_exams_kept",
    "n_exams_skipped",
    "n_leads_seen",
    "n_leads_kept",
    "n_leads_skipped",
    "n_candidate_beats",
    "n_beats_kept",
    "n_beats_skipped",
)


def exam_counts(result: ExamResult) -> Counter[str]:
    counts: Counter[str] = Counter(n_exams_seen=1, n_leads_seen=len(result.leads))
    counts["n_exams_kept" if result.success else "n_exams_skipped"] += 1
    for lead in result.leads:
        candidate = lead.n_graphs + sum(1 for skip in lead.skips if skip.level == "beat")
        counts["n_leads_kept" if lead.valid else "n_leads_skipped"] += 1
        counts["n_candidate_beats"] += candidate
        counts["n_beats_kept"] += lead.n_graphs
        counts["n_beats_skipped"] += candidate - lead.n_graphs
    exam_beat_skips = sum(1 for skip in result.skips if skip.level == "beat")
    if exam_beat_skips > 0:
        counts["n_candidate_beats"] += exam_beat_skips
        counts["n_beats_skipped"] += exam_beat_skips
    return counts


class BuildReport:
    """Streaming report writer + in-memory counters."""

    def __init__(
        self,
        reports_dir: Path,
        *,
        config: DatasetConfig,
        dataset_filename: str,
        hdf5_path: Path,
        write_summary_on_close: bool = True,
    ) -> None:
        self.reports_dir = Path(reports_dir)
        self.reports_dir.mkdir(parents=True, exist_ok=True)
        self.write_summary_on_close = write_summary_on_close

        self.dataset_filename = dataset_filename
        self.hdf5_path = Path(hdf5_path)
        self.config = config

        self.report_path = self.reports_dir / "report.json"
        self.skipped_path = self.reports_dir / "skipped.jsonl"

        self.n_exams_seen = 0
        self.n_exams_kept = 0
        self.n_exams_skipped = 0
        self.n_leads_seen = 0
        self.n_leads_kept = 0
        self.n_leads_skipped = 0
        self.n_candidate_beats = 0
        self.n_beats_kept = 0
        self.n_beats_skipped = 0

        self.n_graphs_written = 0
        self.n_nodes_written = 0
        self.n_edges_written = 0

        self._skip_breakdown: Counter[str] = Counter()
        self._skipped_fp: TextIO | None = None
        self._open_skipped()

    def _open_skipped(self) -> None:
        if self.config.reporting.write_skipped_jsonl:
            self._skipped_fp = open(self.skipped_path, "w", encoding="utf-8")  # noqa: SIM115

    def append_skip(self, event: SkipEvent) -> None:
        self._skip_breakdown[event.reason] += 1
        if self._skipped_fp is not None:
            self._skipped_fp.write(json.dumps(event.to_dict()) + "\n")

    def append_skips(self, events: list[SkipEvent]) -> None:
        for e in events:
            self.append_skip(e)

    def add_counts(self, counts: Counter[str]) -> None:
        for name in _EXAM_COUNT_FIELDS:
            setattr(self, name, getattr(self, name) + int(counts[name]))

    def record_writer_totals(
        self,
        *,
        n_graphs: int,
        n_nodes: int,
        n_edges: int,
    ) -> None:
        self.n_graphs_written = int(n_graphs)
        self.n_nodes_written = int(n_nodes)
        self.n_edges_written = int(n_edges)

    def summary_dict(self) -> dict[str, Any]:
        return {
            "dataset_filename": self.dataset_filename,
            "created_at": datetime.datetime.now(datetime.UTC).isoformat(),
            "dataset_source": self.config.dataset_source,
            "source_variant": self.config.source_variant,
            "config_json": json.loads(self.config.model_dump_json()),
            "counts": {
                **{name: int(getattr(self, name)) for name in _EXAM_COUNT_FIELDS},
                "n_graphs_written": int(self.n_graphs_written),
                "n_nodes_written": int(self.n_nodes_written),
                "n_edges_written": int(self.n_edges_written),
            },
            "skip_breakdown": dict(self._skip_breakdown),
            "qc_config": json.loads(self.config.qc.model_dump_json()),
            "paths": {
                "hdf5": str(self.hdf5_path),
                "skipped_jsonl": str(self.skipped_path),
            },
        }

    def write_summary(self) -> None:
        if self.config.reporting.write_summary_json:
            from ecg_artifact_io import write_json_atomic

            write_json_atomic(self.report_path, self.summary_dict(), overwrite=True)

    def close(self, *, write_summary: bool | None = None) -> None:
        fp = self._skipped_fp
        if fp is not None:
            self._skipped_fp = None
            try:
                fp.flush()
            finally:
                fp.close()
        should_write = self.write_summary_on_close if write_summary is None else write_summary
        if should_write:
            self.write_summary()

    def __enter__(self) -> BuildReport:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close(write_summary=(exc_type is None and self.write_summary_on_close))
