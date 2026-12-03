from __future__ import annotations

import pytest

from explain.figure_labels import (
    METHOD_LABELS,
    REGION_COLORS,
    REGION_LABELS,
)

pytestmark = pytest.mark.unit


def test_semantic_colors_are_distinct() -> None:
    assert len(set(REGION_COLORS.values())) == len(REGION_COLORS)


def test_labels_are_non_empty_and_unique() -> None:
    labels = [*METHOD_LABELS.values(), *REGION_LABELS.values()]
    assert all(label.strip() for label in labels)
    assert len(set(METHOD_LABELS.values())) == len(METHOD_LABELS)
    assert len(set(REGION_LABELS.values())) == len(REGION_LABELS)
