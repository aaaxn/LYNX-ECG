import numpy as np
import pytest

from lynx_ecg.data.limb_leads import LeadOrderError, check_limb_lead_order

pytestmark = pytest.mark.unit


def _exams(n: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    di, dii = rng.standard_normal((n, 2000)), rng.standard_normal((n, 2000))
    limb = np.stack([di, dii, dii - di, -(di + dii) / 2, di - dii / 2, dii - di / 2], axis=1)
    return np.concatenate([limb, rng.standard_normal((n, 6, 2000))], axis=1).astype(np.float32)


@pytest.mark.parametrize(
    "order",
    [
        [0, 1, 2, 4, 5, 3, 6, 7, 8, 9, 10, 11],
        [1, 0, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
        [0, 1, 2, 4, 3, 5, 6, 7, 8, 9, 10, 11],
    ],
)
def test_misordered_limb_leads_fail(order):
    with pytest.raises(LeadOrderError, match="synthetic"):
        check_limb_lead_order(_exams(8)[:, order], context="synthetic")


def test_minority_independent_and_zero_padded_pass():
    rng = np.random.default_rng(1)
    exams = _exams(10)
    exams[:, :, :300] = exams[:, :, -300:] = exams[0] = 0.0
    exams[1:4, 3:6] = rng.standard_normal((3, 3, 2000))
    check_limb_lead_order(exams, context="synthetic")
    exams[:6, 3:6] = rng.standard_normal((6, 3, 2000))
    with pytest.raises(LeadOrderError):
        check_limb_lead_order(exams, context="synthetic")
