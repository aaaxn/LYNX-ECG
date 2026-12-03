import numpy as np
import pytest

from dataset.limb_leads import LeadOrderError, require_limb_lead_identities

pytestmark = pytest.mark.unit

# CODE-Test stores the augmented limb leads as AVL, AVF, AVR.
CODETEST_STORED_ORDER = [0, 1, 2, 4, 5, 3, 6, 7, 8, 9, 10, 11]
DI_DII_SWAPPED = [1, 0, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
AVR_AVL_SWAPPED = [0, 1, 2, 4, 3, 5, 6, 7, 8, 9, 10, 11]


def limb_consistent_exams(n_exams: int, n_samples: int = 2000, seed: int = 0) -> np.ndarray:
    """Return ``[n_exams, 12, n_samples]`` exams in canonical order that obey the limb identities."""
    rng = np.random.default_rng(seed)
    di = rng.standard_normal((n_exams, n_samples))
    dii = rng.standard_normal((n_exams, n_samples))
    limb = np.stack([di, dii, dii - di, -(di + dii) / 2, di - dii / 2, dii - di / 2], axis=1)
    precordial = rng.standard_normal((n_exams, 6, n_samples))
    return np.concatenate([limb, precordial], axis=1).astype(np.float32)


def test_canonical_limb_leads_pass():
    require_limb_lead_identities(limb_consistent_exams(8), context="synthetic")


@pytest.mark.parametrize("order", [CODETEST_STORED_ORDER, DI_DII_SWAPPED, AVR_AVL_SWAPPED])
def test_misordered_limb_leads_fail(order):
    exams = limb_consistent_exams(8)[:, order]
    with pytest.raises(LeadOrderError, match="synthetic"):
        require_limb_lead_identities(exams, context="synthetic")


def test_a_minority_of_exams_with_independent_augmented_leads_passes():
    # 36 of the 827 CODE-Test exams have AVR, AVL and AVF that no order of the
    # limb leads explains. Lead order is a property of the file, so these
    # exams must not reject it, but a majority of them must.
    rng = np.random.default_rng(1)
    exams = limb_consistent_exams(10)
    exams[:4, 3:6] = rng.standard_normal((4, 3, exams.shape[2]))
    require_limb_lead_identities(exams, context="synthetic")
    exams[:6, 3:6] = rng.standard_normal((6, 3, exams.shape[2]))
    with pytest.raises(LeadOrderError):
        require_limb_lead_identities(exams, context="synthetic")


def test_zero_padded_and_all_zero_exams_pass():
    exams = limb_consistent_exams(4)
    exams[:, :, :300] = 0.0
    exams[:, :, -300:] = 0.0
    exams[0] = 0.0
    require_limb_lead_identities(exams, context="synthetic")
