from __future__ import annotations

import tomllib
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_wheel_manifest_matches_src_packages() -> None:
    src_packages = {
        child.name
        for child in (REPO_ROOT / "src").iterdir()
        if child.is_dir() and (child / "__init__.py").is_file()
    }

    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())
    manifest_packages = {
        Path(entry).name
        for entry in pyproject["tool"]["hatch"]["build"]["targets"]["wheel"]["packages"]
    }

    assert manifest_packages == src_packages, (
        "pyproject.toml [tool.hatch.build.targets.wheel].packages is out of sync "
        f"with src/: manifest={manifest_packages!r} src={src_packages!r}"
    )
