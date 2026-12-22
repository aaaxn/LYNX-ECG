"""Build report aggregator and writers for ``report.json`` + ``skipped.jsonl``."""

from __future__ import annotations

import datetime
import json
from collections import Counter
from pathlib import Path
from typing import TextIO

from lynx_ecg.config.dataset import DatasetConfig
from lynx_ecg.data.records import ExamResult, SkipEvent
from lynx_ecg.files import write_json_atomic

_COUNT_FIELDS = (
    "n_exams_seen",
    "n_exams_kept",
    "n_exams_skipped",
    "n_leads_seen",
    "n_leads_kept",
    "n_leads_skipped",
    "n_candidate_beats",
    "n_beats_kept",
    "n_beats_skipped",
    "n_graphs_written",
    "n_nodes_written",
    "n_edges_written",
)


def exam_counts(result: ExamResult) -> Counter[str]:
    beat_skips = sum(s.level == "beat" for s in result.skips)
    return Counter(
        n_exams_seen=1,
        n_exams_kept=int(result.success),
        n_exams_skipped=int(not result.success),
        n_leads_seen=result.n_leads_seen,
        n_leads_kept=result.n_leads_kept,
        n_leads_skipped=result.n_leads_seen - result.n_leads_kept,
        n_candidate_beats=result.n_beats_kept + beat_skips,
        n_beats_kept=result.n_beats_kept,
        n_beats_skipped=beat_skips,
    )


class BuildReport:
    """Streaming report writer and in-memory counters."""

    def __init__(
        self,
        reports_dir: Path,
        *,
        config: DatasetConfig,
        dataset_filename: str,
        hdf5_path: Path,
    ) -> None:
        self.reports_dir = Path(reports_dir)
        self.reports_dir.mkdir(parents=True, exist_ok=True)
        self.dataset_filename = dataset_filename
        self.hdf5_path, self.config = Path(hdf5_path), config
        self.report_path = self.reports_dir / "report.json"
        self.skipped_path = self.reports_dir / "skipped.jsonl"
        self.counts: Counter[str] = Counter()
        self._skip_breakdown: Counter[str] = Counter()
        self._skipped_fp: TextIO | None = (
            open(self.skipped_path, "w", encoding="utf-8")  # noqa: SIM115
            if config.reporting.write_skipped_jsonl
            else None
        )

    def append_skips(self, events: list[SkipEvent]) -> None:
        for e in events:
            self._skip_breakdown[e.reason] += 1
            if self._skipped_fp is not None:
                self._skipped_fp.write(json.dumps(e.to_dict()) + "\n")

    def write_summary(self) -> None:
        if not self.config.reporting.write_summary_json:
            return
        payload = {
            "dataset_filename": self.dataset_filename,
            "created_at": datetime.datetime.now(datetime.UTC).isoformat(),
            "dataset_source": self.config.dataset_source,
            "source_variant": self.config.source_variant,
            "config_json": json.loads(self.config.model_dump_json()),
            "counts": {k: int(self.counts[k]) for k in _COUNT_FIELDS},
            "skip_breakdown": dict(self._skip_breakdown),
            "qc_config": json.loads(self.config.qc.model_dump_json()),
            "paths": {"hdf5": str(self.hdf5_path), "skipped_jsonl": str(self.skipped_path)},
        }
        write_json_atomic(self.report_path, payload, overwrite=True)

    def __enter__(self) -> BuildReport:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if (fp := self._skipped_fp) is not None:
            self._skipped_fp = None
            fp.close()
