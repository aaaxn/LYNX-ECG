from __future__ import annotations

import contextlib
import os
import resource
import signal
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

pytestmark = pytest.mark.integration

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "dataset" / "uncompress_graph_h5.py"


def _run(dataset: Path, output: Path, preexec_fn=None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            *(sys.executable, str(SCRIPT), "--dataset", str(dataset), "--output", str(output)),
            *("--workers", "2", "--slab", "10000", "--min-bytes", "0"),
        ],
        capture_output=True,
        text=True,
        check=False,
        preexec_fn=preexec_fn,
    )


@pytest.fixture
def dataset(tmp_path: Path) -> Path:
    path = tmp_path / "src" / "graphs.h5"
    path.parent.mkdir()
    with h5py.File(path, "w") as f:
        f.create_dataset("node_x", data=np.ones((200_000, 2), np.float32), compression="lzf")
    return path


def test_an_existing_output_stops_the_copy_and_stays_as_it_was(
    dataset: Path, tmp_path: Path
) -> None:
    output = tmp_path / "copy.h5"
    output.write_bytes(b"not hdf5\n")

    completed = _run(dataset, output)

    assert completed.returncode != 0
    assert output.read_bytes() == b"not hdf5\n"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["copy.h5", "src"]


def test_a_failed_write_leaves_no_file(dataset: Path, tmp_path: Path) -> None:
    out_dir = tmp_path / "out"
    out_dir.mkdir()

    def disk_fills_at_512_kib() -> None:
        resource.setrlimit(resource.RLIMIT_FSIZE, (1 << 19, 1 << 19))

    completed = _run(dataset, out_dir / "copy.h5", preexec_fn=disk_fills_at_512_kib)

    assert completed.returncode != 0
    assert "Errno 27" in completed.stderr
    assert list(out_dir.iterdir()) == []


@contextlib.contextmanager
def _copy_with_two_readers(tmp_path: Path):
    dataset = tmp_path / "graphs.h5"
    with h5py.File(dataset, "w") as f:
        f.create_dataset("node_x", data=np.ones((8_000_000, 2), np.float32), compression="lzf")
    out_dir = tmp_path / "out"
    out_dir.mkdir()

    def signals_as_in_a_terminal() -> None:
        signal.signal(signal.SIGINT, signal.SIG_DFL)
        signal.signal(signal.SIGHUP, signal.SIG_DFL)

    proc = subprocess.Popen(
        [
            *(sys.executable, str(SCRIPT), "--dataset", str(dataset)),
            *("--output", str(out_dir / "copy.h5"), "--workers", "2", "--slab", "10000"),
            *("--min-bytes", "0"),
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
        preexec_fn=signals_as_in_a_terminal,
    )
    try:
        readers: list[str] = []
        while proc.poll() is None and len(readers) < 2:
            readers = Path(f"/proc/{proc.pid}/task/{proc.pid}/children").read_text().split()
        yield proc, out_dir, readers
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()


def _alive(pids: list[str]) -> list[str]:
    return [pid for pid in pids if Path(f"/proc/{pid}").exists()]


@pytest.mark.parametrize(
    ("signum", "to_group"),
    [(signal.SIGINT, True), (signal.SIGTERM, True), (signal.SIGTERM, False), (signal.SIGHUP, True)],
    ids=["ctrl-c", "sigterm-group", "sigterm-main", "sighup-group"],
)
def test_a_signal_during_the_copy_ends_it_and_leaves_nothing(
    tmp_path: Path, signum: signal.Signals, to_group: bool
) -> None:
    with _copy_with_two_readers(tmp_path) as (proc, out_dir, readers):
        if to_group:
            os.killpg(proc.pid, signum)
        else:
            proc.send_signal(signum)
        proc.communicate(timeout=30)

        assert proc.returncode == -signum
        assert list(out_dir.iterdir()) == []
        assert _alive(readers) == []


def test_a_killed_reader_fails_the_copy_and_leaves_nothing(tmp_path: Path) -> None:
    with _copy_with_two_readers(tmp_path) as (proc, out_dir, readers):
        os.kill(int(readers[0]), signal.SIGKILL)
        _, stderr = proc.communicate(timeout=30)

        assert proc.returncode == 1
        assert f"reader process {readers[0]} exited with code -9" in stderr
        assert list(out_dir.iterdir()) == []
        assert _alive(readers) == []


def test_a_failed_rename_leaves_no_partial_file(tmp_path: Path) -> None:
    with _copy_with_two_readers(tmp_path) as (proc, out_dir, _):
        (out_dir / "copy.h5").mkdir()
        (out_dir / "copy.h5" / "kept").write_text("")
        _, stderr = proc.communicate(timeout=30)

        assert proc.returncode == 1
        assert "IsADirectoryError" in stderr
        assert [p.name for p in out_dir.iterdir()] == ["copy.h5"]
