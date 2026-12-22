from __future__ import annotations

from pathlib import Path

import pytest

from lynx_ecg.files import staged_artifact

pytestmark = pytest.mark.unit


def test_a_file_appears_whole_or_not_at_all(tmp_path: Path) -> None:
    path = tmp_path / "new folder" / "result.bin"
    with pytest.raises(RuntimeError), staged_artifact(path) as staged:
        staged.write_bytes(b"part")
        raise RuntimeError
    assert list(path.parent.iterdir()) == []

    with staged_artifact(path) as staged:
        staged.write_bytes(b"first")
        assert not path.exists()
    with pytest.raises(FileExistsError), staged_artifact(path) as staged:
        staged.write_bytes(b"second")
    assert path.read_bytes() == b"first"
    with staged_artifact(path, overwrite=True) as staged:
        staged.write_bytes(b"third")
    assert path.read_bytes() == b"third" and list(path.parent.iterdir()) == [path]
