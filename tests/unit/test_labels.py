from __future__ import annotations

import numpy as np
import pytest

from dataset.labels import (
    LabelContractError,
    validate_label_definition,
    validate_label_matrix,
    validate_label_vector,
)

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    ("names", "taxonomy", "kwargs", "match"),
    [
        ((), "tax", {}, "at least one"),
        ("A", "tax", {}, "sequence of strings"),
        (object(), "tax", {}, "sequence of strings"),
        (("A", ""), "tax", {}, "non-empty"),
        (("A", 2), "tax", {}, "strings"),
        (("A", "A"), "tax", {}, "unique"),
        (("A",), "", {}, "non-empty string"),
        (("A",), 1, {}, "non-empty string"),
        (
            ("B", "A"),
            "tax",
            {"expected_names": ("A", "B"), "expected_taxonomy": "tax"},
            "expected order",
        ),
        (
            ("A", "B"),
            "tax2",
            {"expected_names": ("A", "B"), "expected_taxonomy": "tax1"},
            "expected",
        ),
    ],
)
def test_label_definition_validation(names, taxonomy, kwargs, match: str) -> None:
    with pytest.raises(LabelContractError, match=match):
        validate_label_definition(names, taxonomy, context="ctx", **kwargs)
    assert validate_label_definition(("B", "A"), "tax-v1", context="ctx") == (("B", "A"), "tax-v1")


@pytest.mark.parametrize(
    ("values", "match"),
    [
        ([0.0, 0.5], "binary"),
        ([0.0, np.nan], "finite"),
        (["0", "1"], "numeric"),
        (np.array([[0, 1]]), r"shape.*\(2,\)"),
        (np.array([0, 1, 1, 0]), r"shape.*\(2,\)"),
    ],
)
def test_label_vector_validation(values, match: str) -> None:
    with pytest.raises(LabelContractError, match=match):
        validate_label_vector(values, num_classes=2, context="E1")


def test_label_matrix_validation_and_uint8_output() -> None:
    for bad in (np.zeros((1, 2)), np.zeros((2, 3)), np.zeros(4)):
        with pytest.raises(LabelContractError, match=r"shape.*\(2, 2\)"):
            validate_label_matrix(bad, num_exams=2, num_classes=2, context="ann")
    out = validate_label_matrix(
        np.array([[False, True], [1.0, 0.0]]), num_exams=2, num_classes=2, context="ann"
    )
    assert out.dtype == np.uint8 and out.tolist() == [[0, 1], [1, 0]]
