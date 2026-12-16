from __future__ import annotations

import ast
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit
REPO_ROOT = Path(__file__).resolve().parents[2]
WRITE_SITES = {
    ("src/dataset/hdf5_writer.py", "self.path"),
}


def _h5py_open(node: ast.AST) -> ast.Call | None:
    if (
        isinstance(node, ast.Call)
        and ast.unparse(node.func) == "h5py.File"
        and node.args
        and not isinstance(node.args[0], ast.Starred)
    ):
        return node
    return None


def _mode(call: ast.Call) -> str | None:
    mode = (
        call.args[1]
        if len(call.args) > 1
        else (None if any(kw.arg is None for kw in call.keywords) else ast.Constant("r"))
    )
    mode = next((kw.value for kw in call.keywords if kw.arg == "mode"), mode)
    return mode.value if isinstance(mode, ast.Constant) and isinstance(mode.value, str) else None


def _same_scope(node: ast.AST) -> list[ast.AST]:
    nodes = [node]
    for child in ast.iter_child_nodes(node):
        if not isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
            nodes += _same_scope(child)
    return nodes


def _scan(path: Path) -> tuple[list[tuple[int, str]], list[tuple[int, str]]]:
    tree = ast.parse(path.read_text(), filename=str(path))
    staged_calls: set[int] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.With):
            continue
        staged = {
            ast.unparse(it.optional_vars)
            for it in node.items
            if it.optional_vars is not None
            and isinstance(it.context_expr, ast.Call)
            and ast.unparse(it.context_expr.func) == "staged_artifact"
        }
        for inner in _same_scope(node):
            call = _h5py_open(inner)
            if call is not None and ast.unparse(call.args[0]) in staged:
                staged_calls.add(id(call))
    opens = [c for n in ast.walk(tree) if (c := _h5py_open(n)) is not None]
    writes = [
        (c.lineno, ast.unparse(c.args[0]))
        for c in opens
        if _mode(c) not in ("r", None) and id(c) not in staged_calls
    ]
    unread = [(c.lineno, ast.unparse(c.args[0])) for c in opens if _mode(c) is None]
    return writes, unread


def test_hdf5_outputs_are_staged_and_modes_are_literals() -> None:
    unstaged, unread = [], []
    for path in sorted([*REPO_ROOT.glob("src/**/*.py"), *REPO_ROOT.glob("scripts/**/*.py")]):
        rel = path.relative_to(REPO_ROOT).as_posix()
        w, u = _scan(path)
        unstaged += [
            f"{rel}:{ln} h5py.File({what})" for ln, what in w if (rel, what) not in WRITE_SITES
        ]
        unread += [f"{rel}:{ln} h5py.File({what})" for ln, what in u]
    assert not unstaged, f"Unstaged HDF5 writes: {unstaged}"
    assert not unread, f"Non-literal h5py.File modes: {unread}"
