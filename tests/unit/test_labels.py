from __future__ import annotations

import numpy as np
import pytest

from lynx_ecg.data.labels import validate_label_definition, validate_labels

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    ("names", "tax", "match"),
    [
        ((), "tax", "non-empty"),
        ("A", "tax", "sequence of strings"),
        (("A", ""), "tax", "non-empty"),
        (("A", "A"), "tax", "unique"),
        (("A",), "", "non-empty string"),
    ],
)
def test_label_definition_errors(names, tax, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        validate_label_definition(names, tax, context="ctx")


@pytest.mark.parametrize(
    ("values", "match"),
    [
        ([0.0, 0.5], "binary"),
        ([0.0, np.nan], "finite"),
        (["0", "1"], "numeric"),
        ([[0, 1]], "shape"),
    ],
)
def test_label_array_validation(values, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        validate_labels(values, shape=(2,), context="E1")
    out = validate_labels(np.array([[False, True], [1.0, 0.0]]), shape=(2, 2), context="ann")
    assert out.dtype == np.uint8 and out.tolist() == [[0, 1], [1, 0]]
