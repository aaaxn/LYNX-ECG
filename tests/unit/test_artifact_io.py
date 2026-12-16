from __future__ import annotations

import os
from pathlib import Path

import pytest

from ecg_artifact_io import preflight_artifact_package, publish_artifact_package, staged_artifact

pytestmark = pytest.mark.unit


def test_staged_artifact_overwrite_failure_and_create_race(tmp_path: Path, monkeypatch) -> None:
    output = tmp_path / "artifact.bin"
    output.write_bytes(b"replace-me")
    with staged_artifact(output, overwrite=True) as tmp:
        tmp.write_bytes(b"replacement")
        assert output.read_bytes() == b"replace-me"
    assert output.read_bytes() == b"replacement" and list(tmp_path.glob("*.tmp")) == []

    fail_out = tmp_path / "fail.bin"
    with pytest.raises(RuntimeError, match="body failed"), staged_artifact(fail_out) as tmp:
        tmp.write_bytes(b"partial")
        raise RuntimeError("body failed")
    assert not fail_out.exists() and list(tmp_path.glob("*.tmp")) == []

    race_out = tmp_path / "race.bin"
    real_link = os.link
    monkeypatch.setattr(
        os, "link", lambda src, dst: (race_out.write_bytes(b"winner"), real_link(src, dst))
    )
    with pytest.raises(FileExistsError), staged_artifact(race_out) as tmp:
        tmp.write_bytes(b"loser")
    assert (
        race_out.read_bytes() == b"winner" and list(tmp_path.glob(f".{race_out.name}.*.tmp")) == []
    )


def test_artifact_package_symlink_guard_overwrite_and_rollback(tmp_path: Path, monkeypatch) -> None:
    target = tmp_path / "target"
    target.mkdir()
    (target / "protected").write_text("keep")
    link = tmp_path / "link"
    link.symlink_to(target, target_is_directory=True)
    staged = tmp_path / "staged"
    staged.mkdir()
    (staged / "current").write_text("new")
    with pytest.raises(ValueError, match="not a directory"):
        preflight_artifact_package(link, ("current",), overwrite=True)
    with pytest.raises(ValueError, match="not a directory"):
        publish_artifact_package(staged, link, ("current",), overwrite=True)
    assert (target / "protected").read_text() == "keep" and not (target / "current").exists()

    s2, out = tmp_path / "s2", tmp_path / "out"
    s2.mkdir()
    out.mkdir()
    for name in ("a", "b", "c"):
        (s2 / name).write_text(f"new-{name}")
        (out / name).write_text(f"old-{name}")
    publish_artifact_package(s2, out, ("a", "b", "c"), overwrite=True)
    assert [(out / n).read_text() for n in ("a", "b", "c")] == ["new-a", "new-b", "new-c"]

    s3 = tmp_path / "s3"
    s3.mkdir()
    for name in ("a", "b", "c"):
        (s3 / name).write_text(f"v2-{name}")
    real_replace = os.replace
    monkeypatch.setattr(
        os,
        "replace",
        lambda src, dst: (
            (_ for _ in ()).throw(OSError("boom"))
            if Path(dst).name == "b"
            else real_replace(src, dst)
        ),
    )
    with pytest.raises(OSError, match="boom"):
        publish_artifact_package(s3, out, ("a", "b", "c"), overwrite=True)
    assert [(out / n).read_text() for n in ("a", "b", "c")] == ["new-a", "new-b", "new-c"]
