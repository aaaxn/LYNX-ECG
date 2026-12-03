from __future__ import annotations

import pytest

from explain.ecg_taxonomy import (
    EXPECTED_REGION,
    TWELVE_LEAD_DISPLAY_NAMES,
    ECGRegion,
)

pytestmark = pytest.mark.unit


def test_expected_region_pins_the_clinical_mapping() -> None:
    assert EXPECTED_REGION == {
        "1dAVb": ECGRegion.PR,
        "RBBB": ECGRegion.QRS,
        "LBBB": ECGRegion.QRS,
    }


def test_twelve_lead_display_names_are_complete_and_ordered() -> None:
    assert TWELVE_LEAD_DISPLAY_NAMES == (
        "I",
        "II",
        "III",
        "aVR",
        "aVL",
        "aVF",
        "V1",
        "V2",
        "V3",
        "V4",
        "V5",
        "V6",
    )
