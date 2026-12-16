from __future__ import annotations

import pytest

from dataset.prefetch import prefetch_iter

pytestmark = pytest.mark.unit


def test_order_and_completeness():
    assert list(prefetch_iter(range(100))) == list(range(100))


def test_producer_exception_reraised_at_consumer():
    def gen():
        yield 1
        yield 2
        raise RuntimeError("loader blew up")

    it = prefetch_iter(gen())
    assert next(it) == 1
    assert next(it) == 2
    with pytest.raises(RuntimeError, match="loader blew up"):
        next(it)
