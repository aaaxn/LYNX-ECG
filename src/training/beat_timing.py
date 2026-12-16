"""Per-beat timing inputs that the loader derives from the stored beat fields.

All times are in seconds. A beat is one beat graph: the stored span
``[start_sample, end_sample]`` of one lead around its R peak.
"""

from __future__ import annotations

import numpy as np

from dataset.beats import BoundaryType

BEAT_TIMING_FIELDS = (
    "graph_r_peak_sample",
    "graph_start_sample",
    "graph_end_sample",
    "graph_boundary_type",
    "graph_rpeak_polarity",
    "graph_original_num_nodes",
)
BEAT_FEATURE_NAMES = (
    "rr_prev",
    "rr_next",
    "beat_span",
    "log_rr_ratio",
    "hr_local",
    "t_center",
    "first",
    "last",
    "only",
    "rpeak_polarity",
    "log_original_nodes",
)


def beat_timing(
    graph_lead: np.ndarray,
    fields: dict[str, np.ndarray],
    graph_nodes: np.ndarray,
    node_t: np.ndarray,
    sampling_rate: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(node_rpeak_t [N], beat_feat [S, F], beat_rpeak_t [S])`` for one exam.

    The beat graphs of the exam are in (lead, beat) order. ``node_rpeak_t`` is the
    node time minus the R-peak time of its beat. ``rr_prev`` and ``rr_next`` are
    the R-peak intervals to the neighbour beats of the same lead, and 0 where no
    neighbour exists. ``log_rr_ratio`` is ``log(rr_next / rr_prev)`` when both exist,
    else 0. ``hr_local`` is ``60 / mean(present RR) / 100``, else 0. ``t_center`` is
    the R-peak time over 10 s.
    """
    fs = float(sampling_rate)
    r_peak = fields["graph_r_peak_sample"].astype(np.float64) / fs
    start = fields["graph_start_sample"].astype(np.float64) / fs
    end = fields["graph_end_sample"].astype(np.float64) / fs
    boundary = fields["graph_boundary_type"]

    node_rpeak_t = node_t - np.repeat((r_peak - start).astype(np.float32), graph_nodes)

    same_lead = graph_lead[1:] == graph_lead[:-1]
    rr = np.diff(r_peak)
    rr_prev = np.zeros_like(r_peak)
    rr_next = np.zeros_like(r_peak)
    rr_prev[1:] = np.where(same_lead, rr, 0.0)
    rr_next[:-1] = np.where(same_lead, rr, 0.0)
    has_prev = rr_prev > 0
    has_next = rr_next > 0
    both = has_prev & has_next
    log_ratio = np.zeros_like(r_peak)
    log_ratio[both] = np.log(rr_next[both] / rr_prev[both])
    count = has_prev.astype(np.float64) + has_next
    mean_rr = (rr_prev + rr_next) / np.maximum(count, 1.0)
    hr_local = np.where(count > 0, 60.0 / np.maximum(mean_rr, 1e-3) / 100.0, 0.0)

    beat_feat = np.stack(
        [
            rr_prev,
            rr_next,
            end - start + 1.0 / fs,
            log_ratio,
            hr_local,
            r_peak / 10.0,
            boundary == BoundaryType.FIRST,
            boundary == BoundaryType.LAST,
            boundary == BoundaryType.ONLY_BEAT,
            fields["graph_rpeak_polarity"],
            np.log(np.maximum(fields["graph_original_num_nodes"].astype(np.float64), 1.0)),
        ],
        axis=1,
    ).astype(np.float32)
    return node_rpeak_t.astype(np.float32), beat_feat, r_peak.astype(np.float32)
