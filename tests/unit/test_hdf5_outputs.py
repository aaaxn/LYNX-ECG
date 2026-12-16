from __future__ import annotations

import ast
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[2]
WRITE_SITES = {
    ("src/dataset/hdf5_writer.py", "self.payload_file"),
    ("src/dataset/hdf5_writer.py", "self.path"),
    ("scripts/dataset/uncompress_graph_h5.py", "partial"),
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


def _target(call: ast.Call) -> str:
    return ast.unparse(call.args[0])


def _mode(call: ast.Call) -> str | None:
    if len(call.args) > 1:
        mode = call.args[1]
    elif any(kw.arg is None for kw in call.keywords):
        mode = None
    else:
        mode = ast.Constant("r")
    mode = next((kw.value for kw in call.keywords if kw.arg == "mode"), mode)
    if isinstance(mode, ast.Constant) and isinstance(mode.value, str):
        return mode.value
    return None


def _same_scope(node: ast.AST) -> list[ast.AST]:
    nodes = [node]
    for child in ast.iter_child_nodes(node):
        if not isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
            nodes += _same_scope(child)
    return nodes


def _scan(path: Path) -> tuple[list[tuple[int, str]], list[tuple[int, str]]]:
    tree = ast.parse(path.read_text(), filename=str(path))
    staged_calls = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.With):
            continue
        staged = {
            ast.unparse(item.optional_vars)
            for item in node.items
            if item.optional_vars is not None
            and isinstance(item.context_expr, ast.Call)
            and ast.unparse(item.context_expr.func) == "staged_artifact"
        }
        for inner in _same_scope(node):
            call = _h5py_open(inner)
            if call is not None and _target(call) in staged:
                staged_calls.add(id(call))
    opens = [call for node in ast.walk(tree) if (call := _h5py_open(node)) is not None]
    writes = [
        (call.lineno, _target(call))
        for call in opens
        if _mode(call) not in ("r", None) and id(call) not in staged_calls
    ]
    unread = [(call.lineno, _target(call)) for call in opens if _mode(call) is None]
    return writes, unread


def _findings(kind: int) -> list[str]:
    return [
        f"{rel}:{line} h5py.File({what}, ...)"
        for path in sorted([*REPO_ROOT.glob("src/**/*.py"), *REPO_ROOT.glob("scripts/**/*.py")])
        for rel in [path.relative_to(REPO_ROOT).as_posix()]
        for line, what in _scan(path)[kind]
        if kind != 0 or (rel, what) not in WRITE_SITES
    ]


def test_hdf5_outputs_are_written_through_staged_artifact():
    unstaged = _findings(0)

    assert not unstaged, (
        f"These calls open an HDF5 output for writing in place: {unstaged}. A failure or a "
        "signal halfway leaves a partial file under the output name, or truncates an output "
        "that existed. Open the path that ecg_artifact_io.staged_artifact yields, inside its "
        "with block, instead."
    )


def test_hdf5_modes_are_literals():
    unread = _findings(1)

    assert not unread, (
        f"These h5py.File calls pass a mode that this check cannot read as a string literal, "
        f"such as a name or ** forwarding: {unread}. Pass the "
        'literal "r" for a read. For a write, pass the literal mode and open the path that '
        "ecg_artifact_io.staged_artifact yields, inside its with block."
    )
