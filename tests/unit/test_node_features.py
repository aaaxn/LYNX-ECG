from __future__ import annotations

import numpy as np
import pytest

from dataset.builder import _feature_codes
from dataset.kernels import fill_node_features


def _build_node_features(*, amplitude, node_t, beat_duration_sec, feature_names):
    node_x = np.empty((node_t.size, len(feature_names)), dtype=np.float32)
    fill_node_features(
        node_x,
        np.asarray(amplitude, dtype=np.float32),
        np.asarray(node_t, dtype=np.float32),
        float(beat_duration_sec),
        _feature_codes(feature_names),
    )
    return node_x


@pytest.mark.unit
class TestDtConsecutive:
    def test_multi_node(self):
        node_t = np.array([0.0, 0.01, 0.035, 0.06], dtype=np.float32)
        result = _build_node_features(
            amplitude=node_t * 0 + 1.0,
            node_t=node_t,
            beat_duration_sec=0.06,
            feature_names=["amplitude", "dt_consecutive"],
        )
        dt_col = result[:, 1]
        expected = np.array([0.01, 0.025, 0.025, 0.0], dtype=np.float32)
        np.testing.assert_allclose(dt_col, expected, atol=1e-6)


@pytest.mark.unit
class TestBuildNodeFeaturesExisting:
    def test_amplitude_only(self):
        amp = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        node_t = np.array([0.0, 0.01, 0.02], dtype=np.float32)
        result = _build_node_features(
            amplitude=amp, node_t=node_t, beat_duration_sec=0.02, feature_names=["amplitude"]
        )
        assert result.shape == (3, 1)
        np.testing.assert_array_equal(result[:, 0], amp)

    def test_t_norm_beat_uses_beat_duration_not_last_selected_node(self):
        node_t = np.array([0.0, 0.2, 0.6], dtype=np.float32)
        result = _build_node_features(
            amplitude=np.ones(3, dtype=np.float32),
            node_t=node_t,
            beat_duration_sec=1.0,
            feature_names=["amplitude", "t_norm_beat"],
        )
        np.testing.assert_allclose(result[:, 1], [0.0, 0.2, 0.6], atol=1e-6)
