"""Deterministic HDF5 dataset filename derivation."""

from __future__ import annotations

from pathlib import Path

from lynx_ecg.config.dataset import DatasetConfig


def _hz(value: float) -> str:
    return f"{value:g}".replace(".", "p")


def derive_dataset_filename(config: DatasetConfig) -> str:
    """Return ``"<base>.h5"`` deterministically from ``config``."""
    vw = config.node_reduction.vw_pip
    vw_token = f"k{vw.target_nodes}-p{vw.pip_steps}-{vw.metric}"
    if not vw.protect_p_t:
        vw_token += "-nopt"
    if vw.max_gap_ms is not None:
        vw_token += f"-mgap{vw.max_gap_ms:g}ms"
    tokens = [config.dataset_source, config.node_reduction.method, vw_token, config.source_variant]
    if config.ptbxl_label_mapping == "code6_strict":
        tokens.append("code6strict")
    if (sf := config.signal_filter) is not None:
        tokens.append(f"bp{_hz(sf.highpass_hz)}-{_hz(sf.lowpass_hz)}hz-o{sf.order}")
    if config.resample_to_hz is not None:
        tokens.append(f"resample-{config.resample_to_hz:g}hz")
    if config.amplitude_normalization is not None:
        tokens.append("norm-p95med")
    pr = f"{float(config.rpeak_detection.post_r_fraction):.12g}".replace(".", "p")
    tokens += [
        config.graph.type,
        f"compactv2-q{config.graph.amplitude_quant_scale}-pr{pr}",
        "leads-" + "-".join(str(lead) for lead in config.graph_leads),
    ]
    if config.limit_exams is not None:
        tokens.append(f"limit-{config.limit_exams}")
    return "__".join(tokens) + ".h5"


def derive_output_path(config: DatasetConfig, *, repo_root: Path) -> Path:
    if config.output_path is not None:
        return Path(config.output_path)
    return (
        Path(repo_root) / "graph_datasets" / config.dataset_source / derive_dataset_filename(config)
    )


def derive_reports_dir(config: DatasetConfig, *, repo_root: Path) -> Path:
    return (
        Path(repo_root)
        / config.reporting.reports_dir
        / derive_dataset_filename(config).removesuffix(".h5")
    )
