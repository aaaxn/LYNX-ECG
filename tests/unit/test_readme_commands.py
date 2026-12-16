from __future__ import annotations

import re
from itertools import product
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[2]
README = REPO_ROOT / "README.md"
SCRIPTS_README = REPO_ROOT / "scripts/README.md"
TRACKED_PREFIXES = ("configs/", "scripts/", "src/", "tests/", "assets/", "splits/code_v2/")
SHELL_LANGUAGES = {"bash", "sh", "shell"}
ASSIGNMENT_LINE = re.compile(r"""^([A-Z][A-Z0-9_]*)=(?:"[^"\n]*"|'[^'\n]*'|\S*)$""", re.M)


def _expand_braces(path: str) -> list[str]:
    parts = re.split(r"\{([^{}]*)\}", path)
    choices = [part.split(",") if i % 2 else [part] for i, part in enumerate(parts)]
    return ["".join(combo) for combo in product(*choices)]


def _missing(paths: set[str], root: Path) -> list[str]:
    return sorted(
        path
        for raw in paths
        for path in _expand_braces(raw)
        if not any(root.glob(path.rstrip("/")))
    )


def test_readme_names_only_paths_that_exist():
    text = README.read_text()
    named = {
        token.rstrip(".,:)")
        for token in re.findall(r"[\w{}*,./-]+", text)
        if token.startswith(TRACKED_PREFIXES)
    }
    workflows = set(re.findall(r"^\| `([\w/.]+\.(?:py|sh))`", SCRIPTS_README.read_text(), re.M))

    assert len(named) > 20 and len(workflows) >= 10
    missing = _missing(named, REPO_ROOT) + _missing(workflows, REPO_ROOT / "scripts")
    assert not missing, f"The README files name paths that do not exist: {missing}"


def test_readme_code_blocks_read_each_variable_that_a_shell_block_sets():
    blocks = re.findall(r"```(\w*)\n(.*?)```", README.read_text(), re.S)
    code = "\n".join(body for _, body in blocks)
    shell = "\n".join(body for language, body in blocks if language in SHELL_LANGUAGES)
    unused = sorted(
        name
        for name in set(ASSIGNMENT_LINE.findall(shell))
        if not re.search(rf"\b{name}\b(?!=)", code)
    )

    assert not unused, (
        f"A README shell block sets {unused} on a line of its own and no code block reads it. "
        "Delete the assignment or restore the command that reads it."
    )
