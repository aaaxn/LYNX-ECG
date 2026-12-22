"""Writes files so that readers never see a partial one."""

from __future__ import annotations

import contextlib
import json
import os
from collections.abc import Iterator
from pathlib import Path


@contextlib.contextmanager
def staged_artifact(path: Path, *, overwrite: bool = False) -> Iterator[Path]:
    """Yield a new path in the same folder. The file written there moves to ``path`` on success."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    staged = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        yield staged
        if overwrite:
            staged.replace(path)
        else:
            os.link(staged, path)
    finally:
        staged.unlink(missing_ok=True)


def write_json_atomic(path: Path, payload: object, *, overwrite: bool = True) -> None:
    with staged_artifact(path, overwrite=overwrite) as staged:
        staged.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
