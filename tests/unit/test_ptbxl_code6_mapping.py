from __future__ import annotations

import numpy as np
import pytest
import wfdb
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

pytestmark = pytest.mark.unit
_IDX = {name: i for i, name in enumerate(CODE_6CLASS_LABEL_NAMES)}


def _label(scp: dict) -> np.ndarray:
    return code6_labels_from_scp(scp, code6_scp_mapping())


def test_code6_strict_scp_mapping_semantics() -> None:
    assert code6_scp_mapping() == {
        "1dAVb": ("1AVB",),
        "RBBB": ("CRBBB",),
        "LBBB": ("CLBBB",),
        "SB": ("SBRAD",),
        "AF": ("AFIB",),
        "ST": ("STACH",),
    }
    zero_lik = _label({"AFIB": 0.0, "SBRAD": 0.0, "STACH": 0.0})
    assert zero_lik.dtype == np.uint8 and zero_lik.shape == (6,)
    assert (zero_lik[_IDX["AF"]], zero_lik[_IDX["SB"]], zero_lik[_IDX["ST"]]) == (1, 1, 1)
    assert _label({"AFIB": 100.0})[_IDX["AF"]] == 1 and _label({"AFLT": 100.0})[_IDX["AF"]] == 0
    assert (
        _label({"1AVB": 0.0})[_IDX["1dAVb"]] == 1
        and _label({"2AVB": 100.0, "3AVB": 100.0})[_IDX["1dAVb"]] == 0
    )
    assert _label({"IRBBB": 0.0})[_IDX["RBBB"]] == 0 and _label({"ILBBB": 0.0})[_IDX["LBBB"]] == 0
    assert _label({"CRBBB": 0.0})[_IDX["RBBB"]] == 1 and _label({"CLBBB": 0.0})[_IDX["LBBB"]] == 1
    assert _label({"NORM": 100.0, "SR": 0.0, "LVOLT": 0.0}).sum() == 0


@pytest.mark.parametrize(
    ("mapping", "names", "taxonomy", "positive"),
    [
        ("superclass5", PTBXL_SUPERCLASS_NAMES, PTBXL_SUPERCLASS_TAXONOMY, "CD"),
        ("code6_strict", CODE_6CLASS_LABEL_NAMES, PTBXL_CODE6_STRICT_TAXONOMY, "RBBB"),
    ],
)
def test_loader_label_space_and_config_guards(tmp_path, mapping, names, taxonomy, positive) -> None:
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
        "ecg_id,patient_id,strat_fold,scp_codes,filename_hr\n1,7,1,\"{'CRBBB': 100.0}\",records500/00001_hr\n"
    )
    (tmp_path / "scp_statements.csv").write_text(",diagnostic,diagnostic_class\nCRBBB,1,CD\n")
    (sample,) = list(PTBXLLoader(release_dir=tmp_path, sampling_rate=500, label_mapping=mapping))
    assert sample.label_names == names and sample.label_taxonomy == taxonomy
    assert [names[i] for i in np.flatnonzero(sample.labels)] == [positive]

    if mapping == "code6_strict":
        with pytest.raises(ValueError, match="label_mapping"):
            PTBXLLoader(release_dir=tmp_path, sampling_rate=500, label_mapping="code7_made_up")
        with pytest.raises(ValidationError, match="ptbxl_label_mapping"):
            DatasetConfig.model_validate(
                {
                    "dataset_source": "code15",
                    "source_variant": "filtered_400hz",
                    "sampling_rate": 400,
                    "graph_leads": [0, 1, 2],
                    "ptbxl_label_mapping": "code6_strict",
                }
            )
