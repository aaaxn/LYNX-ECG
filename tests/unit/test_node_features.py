from __future__ import annotations

import numpy as np
import pytest

from dataset.builder import _build_node_features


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

    def test_single_node(self):
        node_t = np.array([0.0], dtype=np.float32)
        result = _build_node_features(
            amplitude=np.array([1.0], dtype=np.float32),
            node_t=node_t,
            beat_duration_sec=1.0,
            feature_names=["amplitude", "dt_consecutive"],
        )
        assert result.shape == (1, 2)
        assert result[0, 1] == 0.0

    def test_empty(self):
        node_t = np.array([], dtype=np.float32)
        result = _build_node_features(
            amplitude=np.array([], dtype=np.float32),
            node_t=node_t,
            beat_duration_sec=1.0,
            feature_names=["amplitude", "dt_consecutive"],
        )
        assert result.shape == (0, 2)

    def test_only_dt_consecutive(self):
        node_t = np.array([0.0, 0.05], dtype=np.float32)
        result = _build_node_features(
            amplitude=np.ones(2, dtype=np.float32),
            node_t=node_t,
            beat_duration_sec=0.05,
            feature_names=["amplitude", "t_norm_beat", "dt_consecutive"],
        )
        assert result.shape == (2, 3)
        np.testing.assert_allclose(result[:, 2], [0.05, 0.0], atol=1e-6)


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

    def test_t_norm_beat(self):
        node_t = np.array([0.0, 0.5, 1.0], dtype=np.float32)
        result = _build_node_features(
            amplitude=np.ones(3, dtype=np.float32),
            node_t=node_t,
            beat_duration_sec=1.0,
            feature_names=["amplitude", "t_norm_beat"],
        )
        np.testing.assert_allclose(result[:, 1], [0.0, 0.5, 1.0], atol=1e-6)

    def test_t_norm_beat_uses_beat_duration_not_last_selected_node(self):
        """When the reducer omits the final beat sample, the
        denominator must be the true beat duration, not node_t[-1].

        Here the beat is 1.0 s long but the last selected node sits at 0.6 s.
        Normalising by node_t[-1]=0.6 would wrongly map it to 1.0; normalising
        by beat_duration_sec=1.0 keeps it at 0.6, comparable across beats.
        """
        node_t = np.array([0.0, 0.2, 0.6], dtype=np.float32)
        result = _build_node_features(
            amplitude=np.ones(3, dtype=np.float32),
            node_t=node_t,
            beat_duration_sec=1.0,
            feature_names=["amplitude", "t_norm_beat"],
        )
        np.testing.assert_allclose(result[:, 1], [0.0, 0.2, 0.6], atol=1e-6)
