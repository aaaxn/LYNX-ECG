"""Deterministic compact_nodes_v2 dataset filename derivation."""

from __future__ import annotations

from pathlib import Path

from config.models import DatasetConfig


def _hz(value: float) -> str:
    return f"{value:g}".replace(".", "p")


def _vw_pip_token(config: DatasetConfig) -> str:
    cfg = config.node_reduction.vw_pip
    token = f"k{cfg.target_nodes}-p{cfg.pip_steps}-{cfg.metric}"
    if not cfg.protect_p_t:
        token += "-nopt"
    if cfg.max_gap_ms is not None:
        token += f"-mgap{cfg.max_gap_ms:g}ms"
    return token


def derive_dataset_filename(config: DatasetConfig) -> str:
    """Return ``"<base>.h5"`` deterministically from ``config``."""
    tokens: list[str] = [
        config.dataset_source,
        config.node_reduction.method,
        _vw_pip_token(config),
        config.source_variant,
    ]
    if config.ptbxl_label_mapping == "code6_strict":
        tokens.append("code6strict")
    if config.signal_filter is not None:
        sf = config.signal_filter
        tokens.append(f"bp{_hz(sf.highpass_hz)}-{_hz(sf.lowpass_hz)}hz-o{sf.order}")
    if config.resample_to_hz is not None:
        tokens.append(f"resample-{config.resample_to_hz:g}hz")
    if config.amplitude_normalization is not None:
        tokens.append("norm-p95med")
    tokens.append(config.graph.type)
    pr = f"{float(config.rpeak_detection.post_r_fraction):.12g}".replace(".", "p")
    tokens.append(f"compactv2-q{config.graph.amplitude_quant_scale}-pr{pr}")
    tokens.append("leads-" + "-".join(str(int(lead)) for lead in config.graph_leads))
    if config.limit_exams is not None:
        tokens.append(f"limit-{int(config.limit_exams)}")
    return "__".join(tokens) + ".h5"


def derive_dataset_filename_base(config: DatasetConfig) -> str:
    name = derive_dataset_filename(config)
    return name[:-3] if name.endswith(".h5") else name


def derive_output_path(config: DatasetConfig, *, repo_root: Path) -> Path:
    if config.output_path is not None:
        return Path(config.output_path)
    return (
        Path(repo_root) / "graph_datasets" / config.dataset_source / derive_dataset_filename(config)
    )


def derive_reports_dir(config: DatasetConfig, *, repo_root: Path) -> Path:
    return Path(repo_root) / config.reporting.reports_dir / derive_dataset_filename_base(config)
