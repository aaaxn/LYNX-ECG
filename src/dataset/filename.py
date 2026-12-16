"""Deterministic dataset filename derivation.

Format:

    <source>__<method>__k<K|all>__<variant>__<graph>__leads-X-Y-Z[__limit-N].h5

Tokens are joined by ``__`` (double underscore) so they can be parsed back
unambiguously from filenames. Lead lists are flattened to a single token
``leads-<i>-<j>-<k>`` with sorted unique leads. ``limit_exams`` appears only
when the config sets a non-null limit, marking smoke / debug builds as
distinct from full builds.
"""

from __future__ import annotations

from pathlib import Path

from config.models import DEFAULT_POST_R_FRACTION, DatasetConfig
from dataset.reduction import build_reducer


def _reducer_token(config: DatasetConfig) -> str:
    return build_reducer(config.node_reduction).filename_token


def _hz(value: float) -> str:
    return f"{value:g}".replace(".", "p")


def _signal_filter_token(config: DatasetConfig) -> str | None:
    sf = config.signal_filter
    if sf is None:
        return None
    return f"bp{_hz(sf.highpass_hz)}-{_hz(sf.lowpass_hz)}hz-o{sf.order}"


def _normalization_token(config: DatasetConfig) -> str | None:
    norm = config.amplitude_normalization
    if norm is None:
        return None
    method_tokens = {"p95_lead_median": "p95med"}
    return f"norm-{method_tokens[norm.method]}"


def _label_mapping_token(config: DatasetConfig) -> str | None:
    tokens = {"code6_strict": "code6strict"}
    return tokens.get(config.ptbxl_label_mapping)


def _leads_token(config: DatasetConfig) -> str:
    if config.is_compact_v2:
        leads = [int(lead) for lead in config.graph_leads]
    else:
        leads = sorted({int(lead) for lead in config.graph_leads})
    body = "-".join(str(lead) for lead in leads)
    return f"leads-{body}"


def _limit_token(config: DatasetConfig) -> str | None:
    if config.limit_exams is None:
        return None
    return f"limit-{int(config.limit_exams)}"


def derive_dataset_filename(config: DatasetConfig) -> str:
    """Return ``"<base>.h5"``. Same config → same filename, every time."""
    tokens: list[str] = [
        config.dataset_source,
        config.node_reduction.method,
        _reducer_token(config),
        config.source_variant,
    ]
    label_map_token = _label_mapping_token(config)
    if label_map_token is not None:
        tokens.append(label_map_token)
    sf_token = _signal_filter_token(config)
    if sf_token is not None:
        tokens.append(sf_token)
    if config.resample_to_hz is not None:
        tokens.append(f"resample-{config.resample_to_hz:g}hz")
    norm_token = _normalization_token(config)
    if norm_token is not None:
        tokens.append(norm_token)
    tokens += [
        config.graph.type,
    ]
    if config.is_compact_v2:
        pr = f"{float(config.rpeak_detection.post_r_fraction or DEFAULT_POST_R_FRACTION):.12g}".replace(
            ".", "p"
        )
        tokens.append(f"compactv2-q{config.graph.amplitude_quant_scale}-pr{pr}")
    tokens.append(_leads_token(config))
    limit = _limit_token(config)
    if limit is not None:
        tokens.append(limit)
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
