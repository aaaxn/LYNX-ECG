from __future__ import annotations

import pytest

from models.heads import ClassificationHead

pytestmark = pytest.mark.unit


def test_head_invalid_num_classes():
    with pytest.raises(ValueError, match="num_classes"):
        ClassificationHead(hidden_channels=16, num_classes=0)
