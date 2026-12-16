from __future__ import annotations

import re
from pathlib import Path

import pytest

from cli.evaluate import _parse_args

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[2]
PTBXL_EVAL_SCRIPT = REPO_ROOT / "scripts/evaluation/eval_ptbxl_code6.sh"


def test_ptbxl_eval_script_uses_checkpoint_val_thresholds_only() -> None:
    text = PTBXL_EVAL_SCRIPT.read_text()

    assert "--threshold-mode per_class_val" in text, (
        "eval_ptbxl_code6.sh must score PTB-XL using checkpoint validation thresholds "
        "(--threshold-mode per_class_val). PTB-XL is a held-out test set and never chooses thresholds."
    )
    assert not re.search(r"--threshold-mode\s+(?!per_class_val\b)\S+", text), (
        "eval_ptbxl_code6.sh passes a non-per_class_val threshold mode."
    )
    assert not re.search(r"--tune[-_]?threshold|oracle", text, re.IGNORECASE), (
        "eval_ptbxl_code6.sh must never tune thresholds on PTB-XL."
    )


def test_evaluate_cli_defaults_to_checkpoint_val_thresholds() -> None:
    args = _parse_args(["--ckpt", "run/best_f1_val.pt", "--dataset", "test.h5"])
    assert args.threshold_mode == "per_class_val"
