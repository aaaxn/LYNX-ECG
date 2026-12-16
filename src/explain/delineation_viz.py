from __future__ import annotations

from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from dataset.raw_signal import load_preprocessed_exam_signal
from ecg_artifact_io import staged_artifact
from explain.common_support import RegionDefinitionMethod
from explain.delineation_qc import DelineationRecord
from explain.delineation_workflow import DelineationQCReport, _BeatIndex
from explain.ecg_taxonomy import REGION_ORDER, TWELVE_LEAD_DISPLAY_NAMES
from explain.region_intervention import FixedRegionProtocol, fixed_region_intervals

METHOD_LABELS: dict[RegionDefinitionMethod, str] = {
    RegionDefinitionMethod.FIXED_LEGACY: "Legacy fixed",
    RegionDefinitionMethod.FIXED_STANDARDIZED: "Standardized fixed",
    RegionDefinitionMethod.PROMINENCE: "Prominence",
}

REGION_COLORS: dict[str, str] = {
    "pr": "#0072B2",
    "qrs": "#D55E00",
    "t": "#009E73",
}


def _fixed_regions(
    r_peak_sample: int,
    *,
    sampling_rate: int,
    class_name: str,
    protocol: FixedRegionProtocol,
) -> dict[str, tuple[float, float]]:
    r_peak_t = torch.tensor([r_peak_sample / sampling_rate], dtype=torch.float64)
    intervals = fixed_region_intervals(
        r_peak_t,
        class_name=class_name,
        protocol=protocol,
    )
    starts = intervals.starts[0].cpu().numpy() - r_peak_sample / sampling_rate
    ends = intervals.ends[0].cpu().numpy() - r_peak_sample / sampling_rate
    return {
        name: (float(starts[index]), float(ends[index])) for index, name in enumerate(REGION_ORDER)
    }


def _delineated_regions(
    record: DelineationRecord, sampling_rate: int
) -> dict[str, tuple[float, float]]:
    r = record.r_peak_sample
    regions = {}
    for region, (start, end) in record.fiducials._bounds().items():
        if start is None or end is None:
            raise ValueError("complete triplet requires all five landmarks")
        regions[region.value] = (float(start - r) / sampling_rate, float(end - r) / sampling_rate)
    return regions


def _draw_regions(ax: plt.Axes, regions: dict[str, tuple[float, float]]) -> None:
    for name in REGION_ORDER:
        start, end = regions[name]
        ax.axvspan(start, end, color=REGION_COLORS[name], alpha=0.18, linewidth=0)
        ax.axvline(start, color=REGION_COLORS[name], linewidth=0.55, alpha=0.75)
        ax.axvline(end, color=REGION_COLORS[name], linewidth=0.55, alpha=0.75)
    label = " | ".join(
        f"{name.upper()} {(end - start) * 1_000:.0f} ms" for name, (start, end) in regions.items()
    )
    ax.text(
        0.02,
        0.90,
        f"complete | {label}",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=5.2,
        color="#174D2B",
    )


def _annotate_incomplete(ax: plt.Axes, reasons: str) -> None:
    ax.text(
        0.02,
        0.90,
        f"incomplete: {reasons}",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=5.5,
        color="#8B0000",
        wrap=True,
    )


def _protocol_columns(report: DelineationQCReport) -> tuple[str, str, str]:
    return (
        METHOD_LABELS[RegionDefinitionMethod.FIXED_LEGACY],
        METHOD_LABELS[RegionDefinitionMethod.FIXED_STANDARDIZED],
        f"{METHOD_LABELS[RegionDefinitionMethod.PROMINENCE]}: "
        f"{report.config.selected_prominence_candidate}",
    )


def write_delineation_review_pdf(
    dataset_path: Path,
    report: DelineationQCReport,
    output_path: Path,
    *,
    overwrite: bool = False,
) -> int:
    dataset_path = dataset_path.resolve()
    if report.dataset.path != str(dataset_path):
        raise ValueError("report dataset path does not match the overlay dataset")
    protocol_columns = _protocol_columns(report)
    records = {record.graph_idx: record for record in report.records}
    pages = 0

    with (
        h5py.File(dataset_path, "r") as h5,
        staged_artifact(output_path, overwrite=overwrite) as staged,
    ):
        sampling_rate = int(h5.attrs["sampling_rate"])
        index = _BeatIndex(h5)

        with PdfPages(staged) as pdf:
            for sample in report.review_sample:
                exam_signal = load_preprocessed_exam_signal(h5, sample.exam_idx)
                for beat_index in sample.beat_indices:
                    fig, axes = plt.subplots(
                        len(TWELVE_LEAD_DISPLAY_NAMES),
                        len(protocol_columns),
                        figsize=(19, 22),
                        sharex=False,
                        sharey="row",
                        constrained_layout=True,
                    )
                    fig.suptitle(
                        f"{sample.class_name} | exam {sample.exam_id} "
                        f"(index {sample.exam_idx}) | stored beat {beat_index}",
                        fontsize=14,
                    )
                    for column, title in enumerate(protocol_columns):
                        axes[0, column].set_title(title, fontsize=10)

                    beat_mask = (index.exam == sample.exam_idx) & (index.beat == beat_index)
                    for lead, lead_name in enumerate(TWELVE_LEAD_DISPLAY_NAMES):
                        graph_matches = np.flatnonzero(beat_mask & (index.lead == lead))
                        row = axes[lead]
                        for ax in row:
                            ax.axvline(0.0, color="#555555", linestyle="--", linewidth=0.7)
                            ax.grid(axis="x", alpha=0.12)
                            ax.tick_params(labelsize=6)
                        row[0].set_ylabel(lead_name, rotation=0, labelpad=16, fontsize=8)

                        if graph_matches.size != 1:
                            for ax in row:
                                ax.text(
                                    0.5,
                                    0.5,
                                    "stored beat unavailable",
                                    transform=ax.transAxes,
                                    ha="center",
                                    va="center",
                                    fontsize=7,
                                )
                            continue

                        graph_idx = int(graph_matches[0])
                        start = int(index.start[graph_idx])
                        end = int(index.end[graph_idx])
                        r_peak = int(index.r_peak[graph_idx])
                        samples = np.arange(start, end + 1)
                        x = (samples - r_peak) / sampling_rate
                        y = exam_signal.signal[lead, start : end + 1]
                        if y.shape[0] != x.shape[0]:
                            raise ValueError(
                                f"exam {sample.exam_idx} graph {graph_idx}: waveform slice "
                                "does not match stored beat bounds"
                            )
                        for ax in row:
                            ax.plot(x, y, color="#111111", linewidth=0.7)
                            ax.set_xlim(float(x[0]), float(x[-1]))

                        for ax, protocol in zip(row[:2], FixedRegionProtocol, strict=True):
                            regions = _fixed_regions(
                                r_peak,
                                sampling_rate=sampling_rate,
                                class_name=sample.class_name,
                                protocol=protocol,
                            )
                            _draw_regions(ax, regions)

                        record = records[graph_idx]
                        if record.complete:
                            _draw_regions(row[2], _delineated_regions(record, sampling_rate))
                        else:
                            reasons = ", ".join(reason.value for reason in record.reasons)
                            _annotate_incomplete(row[2], reasons)

                    legend = [
                        Patch(facecolor=color, alpha=0.25, label=name.upper())
                        for name, color in REGION_COLORS.items()
                    ]
                    legend.append(
                        Line2D(
                            [0],
                            [0],
                            color="#555555",
                            linestyle="--",
                            linewidth=0.7,
                            label="Stored R anchor (t=0)",
                        )
                    )
                    fig.legend(handles=legend, loc="upper right", ncol=3, fontsize=8)
                    pdf.savefig(fig, dpi=150)
                    plt.close(fig)
                    pages += 1
    return pages
