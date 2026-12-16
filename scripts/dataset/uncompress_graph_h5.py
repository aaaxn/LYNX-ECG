"""Copy a graph HDF5 with its large datasets stored contiguous and uncompressed.

The loader workers spend most of their time in LZF and shuffle decoding. A copy
without filters removes that work and costs about 1.4x the disk space (317 GB for
code100). Small datasets and all attributes are copied as they are. Reader
processes decode slabs in parallel, and the main process writes them in order.
At most 2 x --workers slabs are in flight, so a slow disk does not fill memory.
The copy is written to <output>.partial and renamed when it is complete. A failed
copy removes the partial file, and so do a reader that dies and Ctrl-C, SIGTERM
or SIGHUP before the rename.
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import signal
import time
from multiprocessing.connection import Connection, wait
from multiprocessing.process import BaseProcess
from pathlib import Path
from typing import NoReturn

import h5py

_src_path: Path
_SIGNALS = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)
_received: list[int] = []


class _Interrupted(BaseException):
    def __init__(self, signum: int) -> None:
        self.signum = signum


def _stop_if_signalled() -> None:
    if _received:
        raise _Interrupted(_received[0])


def _selection(axis: int, lo: int, hi: int) -> tuple[slice, ...]:
    return (slice(None), slice(lo, hi)) if axis == 1 else (slice(lo, hi),)


def _reader(conn: Connection, inherited: list[Connection]) -> None:
    for s in _SIGNALS:
        signal.signal(s, signal.SIG_IGN)
    for c in inherited:
        c.close()
    src = h5py.File(_src_path, "r")
    while True:
        try:
            name, axis, lo, hi = conn.recv()
        except EOFError:
            return
        conn.send(src[name][_selection(axis, lo, hi)])


def _died(process: BaseProcess) -> NoReturn:
    process.join()
    raise RuntimeError(
        f"reader process {process.pid} exited with code {process.exitcode}"
    ) from None


def _send(reader: tuple[BaseProcess, Connection], job: tuple[str, int, int, int]) -> None:
    process, conn = reader
    try:
        conn.send(job)
    except OSError:
        _died(process)


def _receive(readers: list[tuple[BaseProcess, Connection]], i: int):
    process, conn = readers[i]
    sentinels = [p.sentinel for p, _ in readers]
    while not (ready := wait([*sentinels, conn], 0.1)):
        _stop_if_signalled()
    _stop_if_signalled()
    for p, _ in readers:
        if p.sentinel in ready:
            _died(p)
    try:
        return conn.recv()
    except (EOFError, OSError):
        _died(process)


def _copy(src: h5py.File, dst: h5py.File, workers: int, slab: int, min_bytes: int) -> None:
    start = time.time()
    dst.attrs.update(src.attrs)
    slabs = []
    for name, data in src.items():
        _stop_if_signalled()
        if data.nbytes < min_bytes:
            src.copy(data, dst, name=name)
            continue
        out = dst.create_dataset(name, shape=data.shape, dtype=data.dtype)
        out.attrs.update(data.attrs)
        axis = 1 if name == "edge_index" else 0
        n = data.shape[axis]
        slabs += [(name, axis, lo, min(lo + slab, n)) for lo in range(0, n, slab)]
    ctx = mp.get_context("fork")
    readers: list[tuple[BaseProcess, Connection]] = []
    try:
        for _ in range(min(workers, len(slabs))):
            here, there = ctx.Pipe()
            process = ctx.Process(target=_reader, args=(there, [here, *(c for _, c in readers)]))
            process.start()
            there.close()
            readers.append((process, here))
        for i, job in enumerate(slabs[: 2 * len(readers)]):
            _send(readers[i % len(readers)], job)
        for i, (name, axis, lo, hi) in enumerate(slabs):
            values = _receive(readers, i % len(readers))
            if i + 2 * len(readers) < len(slabs):
                _send(readers[i % len(readers)], slabs[i + 2 * len(readers)])
            dst[name][_selection(axis, lo, hi)] = values
            done = i + 1
            if done % 50 == 0 or done == len(slabs):
                print(f"{done}/{len(slabs)} slabs, {time.time() - start:.0f} s", flush=True)
    finally:
        for process, _ in readers:
            process.kill()
        for process, conn in readers:
            process.join()
            conn.close()


def main() -> None:
    global _src_path
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dataset", required=True, type=Path, help="Graph HDF5 to copy.")
    parser.add_argument("--output", required=True, type=Path, help="Uncompressed copy to write.")
    parser.add_argument("--workers", type=int, default=14, help="Reader processes.")
    parser.add_argument(
        "--slab", type=int, default=1 << 26, help="Elements per read along the long axis."
    )
    parser.add_argument(
        "--min-bytes",
        type=int,
        default=1 << 30,
        help="Datasets smaller than this are copied with their filters.",
    )
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"--output {args.output} exists")
    _src_path = args.dataset
    for s in _SIGNALS:
        if signal.getsignal(s) != signal.SIG_IGN:
            signal.signal(s, lambda signum, _: _received.append(signum))
    partial = args.output.with_name(args.output.name + ".partial")
    dst = h5py.File(partial, "w-")
    try:
        with dst, h5py.File(args.dataset, "r") as src:
            _copy(src, dst, args.workers, args.slab, args.min_bytes)
        _stop_if_signalled()
        for s in _SIGNALS:
            signal.signal(s, signal.SIG_IGN)
        partial.rename(args.output)
    except BaseException:
        partial.unlink()
        raise


if __name__ == "__main__":
    try:
        main()
    except _Interrupted as e:
        signal.signal(e.signum, signal.SIG_DFL)
        os.kill(os.getpid(), e.signum)
