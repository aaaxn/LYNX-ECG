"""Tests for the PTB-XL CODE-6 label mapping.

Covers the pure mapping functions (presence semantics, the AFIB-only /
1AVB-only / complete-BBB-only rules, canonical class order), the loader's label-space
selection, and the config validator that scopes the mapping to PTB-XL.
"""

from __future__ import annotations

import numpy as np
import pytest
from pydantic import ValidationError

from config.models import DatasetConfig
from dataset.loaders import CODE_6CLASS_LABEL_NAMES
from dataset.loaders.ptbxl import (
    PTBXL_CODE6_STRICT_TAXONOMY,
    PTBXL_SUPERCLASS_NAMES,
    PTBXL_SUPERCLASS_TAXONOMY,
    PTBXLLoader,
    code6_labels_from_scp,
    code6_scp_mapping,
)

_IDX = {name: i for i, name in enumerate(CODE_6CLASS_LABEL_NAMES)}


def _label(scp: dict) -> np.ndarray:
    return code6_labels_from_scp(scp, code6_scp_mapping())


@pytest.mark.unit
def test_strict_mapping_table():
    m = code6_scp_mapping()
    assert m == {
        "1dAVb": ("1AVB",),
        "RBBB": ("CRBBB",),
        "LBBB": ("CLBBB",),
        "SB": ("SBRAD",),
        "AF": ("AFIB",),
        "ST": ("STACH",),
    }


@pytest.mark.unit
def test_presence_ignores_zero_likelihood():
    out = _label({"AFIB": 0.0, "SBRAD": 0.0, "STACH": 0.0})
    assert out[_IDX["AF"]] == 1
    assert out[_IDX["SB"]] == 1
    assert out[_IDX["ST"]] == 1


@pytest.mark.unit
def test_af_is_afib_only_not_aflt():
    assert _label({"AFIB": 100.0})[_IDX["AF"]] == 1
    assert _label({"AFLT": 100.0})[_IDX["AF"]] == 0


@pytest.mark.unit
def test_1davb_is_first_degree_only():
    assert _label({"1AVB": 0.0})[_IDX["1dAVb"]] == 1
    assert _label({"2AVB": 100.0})[_IDX["1dAVb"]] == 0
    assert _label({"3AVB": 100.0})[_IDX["1dAVb"]] == 0


@pytest.mark.unit
def test_incomplete_bbb_codes_do_not_count():
    assert _label({"IRBBB": 0.0})[_IDX["RBBB"]] == 0
    assert _label({"ILBBB": 0.0})[_IDX["LBBB"]] == 0
    assert _label({"CRBBB": 0.0})[_IDX["RBBB"]] == 1
    assert _label({"CLBBB": 0.0})[_IDX["LBBB"]] == 1


@pytest.mark.unit
def test_output_shape_dtype_and_order():
    out = _label({"CRBBB": 0.0, "STACH": 0.0})
    assert out.shape == (len(CODE_6CLASS_LABEL_NAMES),)
    assert out.dtype == np.uint8
    expected = np.zeros(6, dtype=np.uint8)
    expected[_IDX["RBBB"]] = 1
    expected[_IDX["ST"]] = 1
    np.testing.assert_array_equal(out, expected)


@pytest.mark.unit
def test_no_mapped_code_is_all_zero_undiagnosed():
    out = _label({"NORM": 100.0, "SR": 0.0, "LVOLT": 0.0})
    assert out.sum() == 0


@pytest.mark.unit
@pytest.mark.parametrize(
    "mapping,names,taxonomy,positive",
    [
        ("superclass5", PTBXL_SUPERCLASS_NAMES, PTBXL_SUPERCLASS_TAXONOMY, "CD"),
        ("code6_strict", CODE_6CLASS_LABEL_NAMES, PTBXL_CODE6_STRICT_TAXONOMY, "RBBB"),
    ],
)
def test_loader_label_space(tmp_path, mapping, names, taxonomy, positive):
    """A complete RBBB exam is CD in the superclass space and RBBB in CODE-6."""
    import wfdb

    (tmp_path / "records500").mkdir()
    wfdb.wrsamp(
        "00001_hr",
        fs=500,
        units=["mV"],
        sig_name=["I"],
        p_signal=np.linspace(-1.0, 1.0, 10)[:, None],
        write_dir=str(tmp_path / "records500"),
    )
    (tmp_path / "ptbxl_database.csv").write_text(
        "ecg_id,patient_id,strat_fold,scp_codes,filename_hr\n"
        "1,7,1,\"{'CRBBB': 100.0}\",records500/00001_hr\n"
    )
    (tmp_path / "scp_statements.csv").write_text(",diagnostic,diagnostic_class\nCRBBB,1,CD\n")

    loader = PTBXLLoader(release_dir=tmp_path, sampling_rate=500, label_mapping=mapping)
    (sample,) = list(loader)

    assert sample.label_names == names
    assert sample.label_taxonomy == taxonomy
    assert [names[i] for i in np.flatnonzero(sample.labels)] == [positive]


@pytest.mark.unit
def test_loader_rejects_unknown_mapping(tmp_path):
    with pytest.raises(ValueError, match="label_mapping"):
        PTBXLLoader(release_dir=tmp_path, sampling_rate=500, label_mapping="code7_made_up")


def _dataset_cfg(**overrides) -> dict:
    base = {
        "dataset_source": "ptbxl",
        "source_variant": "500hz",
        "sampling_rate": 500,
        "graph_leads": [0, 1, 2],
        "node_reduction": {"method": "turning_points", "turning_points": {"cutoff_hz": 40.0}},
    }
    base.update(overrides)
    return base


@pytest.mark.unit
def test_config_rejects_code6_for_non_ptbxl():
    with pytest.raises(ValidationError, match="ptbxl_label_mapping"):
        DatasetConfig.model_validate(
            _dataset_cfg(
                dataset_source="code15",
                source_variant="filtered_400hz",
                sampling_rate=400,
                ptbxl_label_mapping="code6_strict",
            )
        )
