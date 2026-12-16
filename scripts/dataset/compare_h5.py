"""Compare two compact_nodes_v2 HDF5 files and fail on the first difference."""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import NamedTuple

import h5py
import numpy as np

BUILD_ATTRS = frozenset({"created_at", "created_by_version"})
BUILD_CONFIG_FIELDS = (("output_path",), ("build", "jobs"), ("build", "overwrite"))
BLOCK_ELEMENTS = 1 << 25


def _split_config(text: str) -> tuple[dict, dict]:
    cfg, run = json.loads(text), {}
    for path in BUILD_CONFIG_FIELDS:
        parent = cfg
        for key in path[:-1]:
            parent = parent[key]
        run[".".join(path)] = parent.pop(path[-1])
    return cfg, run


def _objects(f: h5py.File) -> dict[str, str]:
    found: dict[str, str] = {}
    f.visititems(lambda name, obj: found.__setitem__(name, type(obj).__name__))
    return found


def _attrs_equal(a: object, b: object) -> bool:
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        a, b = np.asarray(a), np.asarray(b)
        return a.dtype == b.dtype and a.shape == b.shape and bool(np.array_equal(a, b))
    return type(a) is type(b) and a == b


def _compare_attrs(name: str, ref: h5py.AttributeManager, new: h5py.AttributeManager) -> list[str]:
    if set(ref) != set(new):
        sys.exit(f"FAIL {name or '/'}: attribute names differ: {sorted(set(ref) ^ set(new))}")
    build_only = []
    for key in sorted(ref):
        if _attrs_equal(ref[key], new[key]):
            continue
        if not name and key == "config_json":
            (rc, rr), (nc, nr) = map(_split_config, (ref[key], new[key]))
            if rc != nc:
                sys.exit(f"FAIL /: attribute 'config_json' differs outside {BUILD_CONFIG_FIELDS}")
            build_only += [
                f"/:config_json {f} ({rr[f]!r} -> {nr[f]!r})" for f in rr if rr[f] != nr[f]
            ]
            continue
        if key not in BUILD_ATTRS:
            sys.exit(f"FAIL {name or '/'}: attribute {key!r} differs: {ref[key]!r} != {new[key]!r}")
        build_only.append(f"{name or '/'}:{key} ({ref[key]!r} -> {new[key]!r})")
    return build_only


def _bits(v: np.ndarray) -> np.ndarray:
    return (
        v if v.dtype.kind == "O" else (v.view(f"u{v.dtype.itemsize}") if v.dtype.kind == "f" else v)
    )


def _kind(name: str) -> str:
    return (
        "exam_ptr"
        if name in ("exam_beat_ptr", "exam_graph_ptr", "exam_node_ptr")
        else name.split("_", 1)[0]
    )


def _compare_block(ref_path: str, new_path: str, name: str, lo: int, hi: int) -> str | None:
    with h5py.File(ref_path, "r") as ref, h5py.File(new_path, "r") as new:
        a, b = _bits(ref[name][lo:hi]), _bits(new[name][lo:hi])
        if a.shape == b.shape and np.array_equal(a, b):
            return None
        diff = np.argwhere(a != b)[0]
        diff[0] += lo
        return f"FAIL {name}: first difference at index {tuple(int(i) for i in diff)}"


class Run(NamedTuple):
    ref_start: int
    ref_stop: int
    rows: dict[str, tuple[int, int, int, int]]


def _compare_runs(ref_path: str, new_path: str, runs: list[Run]) -> str | None:
    with h5py.File(ref_path, "r") as ref, h5py.File(new_path, "r") as new:
        names = sorted(n for n in ref if _kind(n) in ("beat", "graph", "node"))
        for a, b, rows in runs:
            for name in names:
                r0, r1, n0, n1 = rows[_kind(name)]
                x, y = _bits(ref[name][r0:r1]), _bits(new[name][n0:n1])
                if x.shape != y.shape or not np.array_equal(x, y):
                    return f"FAIL {name}: differs within reference exams [{a}, {b})"
    return None


def _run_pool(workers: int, fn, items: list) -> None:
    with ProcessPoolExecutor(workers) as pool:
        for job in [pool.submit(fn, *item) for item in items]:
            failure = job.result()
            if failure is not None:
                pool.shutdown(cancel_futures=True)
                sys.exit(failure)


def _main_by_exam(args: argparse.Namespace) -> int:
    with h5py.File(args.reference, "r") as ref, h5py.File(args.candidate, "r") as new:
        ro, no = _objects(ref), _objects(new)
        if ro != no:
            sys.exit(f"FAIL objects differ: {sorted(set(ro.items()) ^ set(no.items()))}")
        build_only = _compare_attrs("", ref.attrs, new.attrs)
        for name in ro:
            a, b = ref[name], new[name]
            if a.dtype != b.dtype or a.shape != b.shape:
                sys.exit(f"FAIL {name}: dtype/shape {a.dtype}{a.shape} != {b.dtype}{b.shape}")
            build_only += _compare_attrs(name, a.attrs, b.attrs)
        ref_ids, new_ids = ref["exam_id"][:], new["exam_id"][:]
        pos = {eid: i for i, eid in enumerate(new_ids.tolist())}
        missing = [x for x in ref_ids.tolist() if x not in pos]
        if missing or len(pos) != len(new_ids):
            sys.exit(f"FAIL exam_id sets differ ({len(missing)} reference exams missing)")
        new_idx = np.array([pos[x] for x in ref_ids.tolist()], dtype=np.int64)
        for name in sorted(n for n in ro if _kind(n) == "exam"):
            if not np.array_equal(_bits(ref[name][:]), _bits(new[name][:][new_idx])):
                sys.exit(f"FAIL {name}: differs after matching exams by exam_id")
        rr = {k: ref[f"exam_{k}_ptr"][:] for k in ("beat", "graph", "node")}
        nr = {k: new[f"exam_{k}_ptr"][:] for k in ("beat", "graph", "node")}
        for k in ("beat", "graph", "node"):
            if not np.array_equal(np.diff(rr[k]), np.diff(nr[k])[new_idx]):
                sys.exit(f"FAIL exam_{k}_ptr: per-exam counts differ after matching by exam_id")

    n_exams = len(ref_ids)
    starts = np.r_[0, np.flatnonzero(np.diff(new_idx) != 1) + 1]
    runs = [
        Run(
            a,
            min(a + 8192, stop),
            {
                k: (
                    int(rr[k][a]),
                    int(rr[k][min(a + 8192, stop)]),
                    int(nr[k][int(new_idx[a])]),
                    int(nr[k][int(new_idx[a]) + min(a + 8192, stop) - a]),
                )
                for k in rr
            },
        )
        for start, stop in zip(starts.tolist(), [*starts[1:].tolist(), n_exams], strict=True)
        for a in range(start, stop, 8192)
    ]
    _run_pool(
        args.workers, _compare_runs, [(str(args.reference), str(args.candidate), [r]) for r in runs]
    )
    for line in build_only:
        print(f"build attribute differs: {line}")
    print(
        f"OK: {len(ro)} datasets equal for all {n_exams} exams matched by exam_id ({int(np.sum(new_idx != np.arange(n_exams)))} moved)"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference", type=Path)
    p.add_argument("candidate", type=Path)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--exams", type=int, default=None)
    p.add_argument("--by-exam-id", action="store_true")
    args = p.parse_args(argv)
    if args.by_exam_id:
        return _main_by_exam(args)

    with h5py.File(args.reference, "r") as ref, h5py.File(args.candidate, "r") as new:
        ro, no = _objects(ref), _objects(new)
        if ro != no:
            sys.exit(f"FAIL objects differ: {sorted(set(ro.items()) ^ set(no.items()))}")
        build_only = [] if args.exams is not None else _compare_attrs("", ref.attrs, new.attrs)
        prefix = None
        if args.exams is not None:

            def _pfx(f: h5py.File) -> dict[str, int]:
                return {
                    "exam": args.exams,
                    "exam_ptr": args.exams + 1,
                    **{k: int(f[f"exam_{k}_ptr"][args.exams]) for k in ("beat", "graph", "node")},
                }

            prefix = _pfx(ref)
            if prefix != _pfx(new):
                sys.exit(f"FAIL prefix lengths differ: {prefix} != {_pfx(new)}")
        blocks = []
        for name, kind in sorted(ro.items()):
            if kind == "Group":
                continue
            a, b = ref[name], new[name]
            if a.dtype != b.dtype or h5py.check_string_dtype(a.dtype) != h5py.check_string_dtype(
                b.dtype
            ):
                sys.exit(f"FAIL {name}: dtype {a.dtype} != {b.dtype}")
            if prefix is None:
                if a.shape != b.shape:
                    sys.exit(f"FAIL {name}: shape {a.shape} != {b.shape}")
                build_only += _compare_attrs(name, a.attrs, b.attrs)
                length = a.shape[0]
            else:
                length = prefix[_kind(name)]
            step = max(1, BLOCK_ELEMENTS // max(1, int(np.prod(a.shape)) // max(1, a.shape[0])))
            blocks += [
                (str(args.reference), str(args.candidate), name, lo, min(lo + step, length))
                for lo in range(0, length, step)
            ]

    _run_pool(args.workers, _compare_block, blocks)
    for line in build_only:
        print(f"build attribute differs: {line}")
    print(
        f"OK: {sum(k == 'Dataset' for k in ro.values())} datasets, {len(blocks)} blocks equal over {'all exams' if prefix is None else f'first {args.exams} exams'}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
