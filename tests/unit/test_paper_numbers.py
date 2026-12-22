from __future__ import annotations

import gzip
import hashlib
import re
from pathlib import Path

import pandas as pd
import pytest

from lynx_ecg.config.training import load_train_preset

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[2]
CODE_V2_SPLIT = REPO_ROOT / "splits/code_v2/splits.csv.gz"
CODE_V2_README = REPO_ROOT / "splits/code_v2/README.md"


def _trainable_parameters(preset_name: str) -> int:
    preset = load_train_preset(REPO_ROOT / "configs/train" / f"{preset_name}.json")
    model = preset.model.build(num_classes=6, num_leads=12)
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def test_canonical_presets_parameter_counts():
    assert _trainable_parameters("code100_chain") == 1_250_091
    assert _trainable_parameters("code100_visibility") == 1_211_243
    assert _trainable_parameters("code100_visibility_cyclic_ipw") == 1_211_243


def test_code_v2_readme_states_the_counts_and_the_hash_of_the_split_file():
    digest = hashlib.sha256(CODE_V2_SPLIT.read_bytes()).hexdigest()
    with gzip.open(CODE_V2_SPLIT) as f:
        split = pd.read_csv(f)
    readme = CODE_V2_README.read_text()
    stated = {
        name: tuple(int(cell.replace(",", "")) for cell in cells)
        for name, *cells in re.findall(
            r"^\|\s*(train|val|test)\s*\|\s*\**([\d,]+)\**\s*\|[^|]+\|\s*\**([\d,]+)\**\s*\|\s*\**([\d,]+)\**\s*\|\s*$",
            readme,
            re.M,
        )
    }

    assert digest == "64de90e3fbccbb5b23a4f358bdb4204aacdeb6ab4fd3cb523a3e6e1f9058d8bd"
    assert digest in readme, "splits/code_v2/README.md must state this hash."
    assert list(split.columns) == ["exam_id", "split", "in_code15"]
    assert split["exam_id"].is_unique
    counts = split.groupby("split")["in_code15"].agg(["size", "sum"])
    assert stated == {
        name: (int(row["size"]), int(row["sum"]), int(row["size"] - row["sum"]))
        for name, row in counts.iterrows()
    }, "The table of splits/code_v2/README.md must state the counts of the split file."
