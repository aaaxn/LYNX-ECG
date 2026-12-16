from __future__ import annotations

import numpy as np
import pytest

from dataset.kernels import (
    FEATURE_AMPLITUDE,
    FEATURE_DT_CONSECUTIVE,
    FEATURE_T_NORM_BEAT,
    fill_node_features,
)

pytestmark = pytest.mark.unit

_CODES = {
    "amplitude": FEATURE_AMPLITUDE,
    "t_norm_beat": FEATURE_T_NORM_BEAT,
    "dt_consecutive": FEATURE_DT_CONSECUTIVE,
}


def _build(*, amplitude, node_t, beat_duration_sec, feature_names):
    node_x = np.empty((node_t.size, len(feature_names)), dtype=np.float32)
    fill_node_features(
        node_x,
        np.asarray(amplitude, dtype=np.float32),
        np.asarray(node_t, dtype=np.float32),
        float(beat_duration_sec),
        np.array([_CODES[n] for n in feature_names], dtype=np.int64),
    )
    return node_x


def test_fill_node_features_amplitude_t_norm_and_dt_consecutive():
    node_t = np.array([0.0, 0.2, 0.6], dtype=np.float32)
    amp = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    res = _build(
        amplitude=amp,
        node_t=node_t,
        beat_duration_sec=1.0,
        feature_names=["amplitude", "t_norm_beat", "dt_consecutive"],
    )
    np.testing.assert_array_equal(res[:, 0], amp)
    np.testing.assert_allclose(res[:, 1], [0.0, 0.2, 0.6], atol=1e-6)
    np.testing.assert_allclose(res[:, 2], [0.2, 0.4, 0.0], atol=1e-6)
