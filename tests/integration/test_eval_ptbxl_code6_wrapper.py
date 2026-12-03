from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

pytestmark = pytest.mark.integration


def test_external_evaluation_requires_explicit_checkpoints() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    script = repo_root / "scripts" / "evaluation" / "eval_ptbxl_code6.sh"

    completed = subprocess.run(
        [str(script)],
        cwd=repo_root,
        text=True,
        capture_output=True,
        check=False,
    )

    assert completed.returncode == 2
    assert "usage:" in completed.stderr
    assert "trial_013" not in completed.stderr
