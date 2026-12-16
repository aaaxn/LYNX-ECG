"""Compare two graph-dataset HDF5 files and fail on the first difference.

The two files must have the same groups, datasets, shapes, dtypes, and
attributes, and every stored value must be bitwise equal (floats are compared
as raw bits, so -0.0 differs from 0.0). Chunking and compression may differ.
Attributes in BUILD_ATTRS describe the build only; a difference there is
listed but does not fail. The root ``config_json`` must be equal except for
the run settings in BUILD_CONFIG_FIELDS (output path, job count, overwrite),
which are listed the same way.

``--by-exam-id`` matches exams by ``exam_id`` instead of by position. Both files
must hold the same exams; each exam's rows, graphs, nodes, and edges must be
bitwise equal, with ``graph_exam_index`` and the CSR pointers compared as the
exam and the per-graph counts they encode. It prints how many exam positions
differ.

``--exams N`` compares only the first N exams of both files: the exam rows,
the graphs they own, and the nodes and edges of those graphs. It skips the
shape and attribute checks.
"""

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
    config = json.loads(text)
    run = {}
    for path in BUILD_CONFIG_FIELDS:
        parent = config
        for key in path[:-1]:
            parent = parent[key]
        run[".".join(path)] = parent.pop(path[-1])
    return config, run


def _objects(f: h5py.File) -> dict[str, str]:
    found: dict[str, str] = {}

    def visit(name: str, obj: object) -> None:
        found[name] = type(obj).__name__

    f.visititems(visit)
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
            (ref_config, ref_run), (new_config, new_run) = map(_split_config, (ref[key], new[key]))
            if ref_config != new_config:
                sys.exit(f"FAIL /: attribute 'config_json' differs outside {BUILD_CONFIG_FIELDS}")
            build_only += [
                f"/:config_json {field} ({ref_run[field]!r} -> {new_run[field]!r})"
                for field in ref_run
                if ref_run[field] != new_run[field]
            ]
            continue
        if key not in BUILD_ATTRS:
            sys.exit(f"FAIL {name or '/'}: attribute {key!r} differs: {ref[key]!r} != {new[key]!r}")
        build_only.append(f"{name or '/'}:{key} ({ref[key]!r} -> {new[key]!r})")
    return build_only


def _bits(values: np.ndarray) -> np.ndarray:
    if values.dtype.kind == "O":
        return values
    return values.view(f"u{values.dtype.itemsize}") if values.dtype.kind == "f" else values


def _compare_block(
    ref_path: str, new_path: str, name: str, axis: int, lo: int, hi: int
) -> str | None:
    with h5py.File(ref_path, "r") as ref, h5py.File(new_path, "r") as new:
        index = (slice(None),) * axis + (slice(lo, hi),)
        a, b = _bits(ref[name][index]), _bits(new[name][index])
        if a.shape == b.shape and np.array_equal(a, b):
            return None
        diff = np.argwhere(a != b)[0]
        diff[axis] += lo
        return f"FAIL {name}: first difference at index {tuple(int(i) for i in diff)}"


def _exam_row_starts(f: h5py.File) -> dict[str, np.ndarray]:
    graph_start = np.searchsorted(f["graph_exam_index"][:], np.arange(f["exam_id"].shape[0] + 1))
    return {
        "graph": graph_start,
        "node": f["graph_node_ptr"][:][graph_start],
        "edge": f["graph_edge_ptr"][:][graph_start],
    }


class Run(NamedTuple):
    ref_start: int
    ref_stop: int
    rows: dict[str, tuple[int, int, int, int]]


def _compare_runs(ref_path: str, new_path: str, runs: list[Run]) -> str | None:
    with h5py.File(ref_path, "r") as ref, h5py.File(new_path, "r") as new:
        names = sorted(n for n in ref if _kind(n) in ("graph", "graph_ptr", "node", "edge"))
        for a, b, rows in runs:
            for name in names:
                kind = _kind(name)
                r0, r1, n0, n1 = rows["graph" if kind == "graph_ptr" else kind]
                if kind == "graph_ptr":
                    x, y = np.diff(ref[name][r0 : r1 + 1]), np.diff(new[name][n0 : n1 + 1])
                elif name == "graph_exam_index":
                    x, y = ref[name][r0:r1] - a, new[name][n0:n1] - new[name][n0]
                elif name == "edge_index":
                    x, y = ref[name][:, r0:r1], new[name][:, n0:n1]
                else:
                    x, y = _bits(ref[name][r0:r1]), _bits(new[name][n0:n1])
                if x.shape != y.shape or not np.array_equal(x, y):
                    return f"FAIL {name}: differs within reference exams [{a}, {b})"
    return None


def _main_by_exam(args: argparse.Namespace) -> int:
    with h5py.File(args.reference, "r") as ref, h5py.File(args.candidate, "r") as new:
        ref_objects, new_objects = _objects(ref), _objects(new)
        if ref_objects != new_objects:
            sys.exit(
                f"FAIL objects differ: {sorted(set(ref_objects.items()) ^ set(new_objects.items()))}"
            )
        build_only = _compare_attrs("", ref.attrs, new.attrs)
        for name in ref_objects:
            a, b = ref[name], new[name]
            if a.dtype != b.dtype or a.shape != b.shape:
                sys.exit(f"FAIL {name}: dtype/shape {a.dtype}{a.shape} != {b.dtype}{b.shape}")
            build_only += _compare_attrs(name, a.attrs, b.attrs)
        ref_ids, new_ids = ref["exam_id"][:], new["exam_id"][:]
        position = {exam_id: i for i, exam_id in enumerate(new_ids.tolist())}
        missing = [x for x in ref_ids.tolist() if x not in position]
        if missing or len(position) != len(new_ids):
            sys.exit(f"FAIL exam_id sets differ ({len(missing)} reference exams missing)")
        new_index = np.array([position[x] for x in ref_ids.tolist()], dtype=np.int64)
        for name in sorted(n for n in ref_objects if _kind(n) == "exam"):
            if not np.array_equal(_bits(ref[name][:]), _bits(new[name][:][new_index])):
                sys.exit(f"FAIL {name}: differs after matching exams by exam_id")
        ref_ranges, new_ranges = _exam_row_starts(ref), _exam_row_starts(new)
    n_exams = len(ref_ids)
    moved = int(np.sum(new_index != np.arange(n_exams)))
    starts = np.r_[0, np.flatnonzero(np.diff(new_index) != 1) + 1]
    runs: list[Run] = []
    step = 8192
    for start, stop in zip(starts.tolist(), [*starts[1:].tolist(), n_exams], strict=True):
        for a in range(start, stop, step):
            b = min(a + step, stop)
            ja, jb = int(new_index[a]), int(new_index[a]) + (b - a)
            rows = {
                kind: (
                    int(ref_ranges[kind][a]),
                    int(ref_ranges[kind][b]),
                    int(new_ranges[kind][ja]),
                    int(new_ranges[kind][jb]),
                )
                for kind in ref_ranges
            }
            runs.append(Run(a, b, rows))
    print(f"comparing {n_exams} exams by exam_id in {len(runs)} runs", flush=True)
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = [
            pool.submit(_compare_runs, str(args.reference), str(args.candidate), [run])
            for run in runs
        ]
        for job in jobs:
            failure = job.result()
            if failure is not None:
                pool.shutdown(cancel_futures=True)
                sys.exit(failure)
    for line in build_only:
        print(f"build attribute differs: {line}")
    print(f"exam order differs at {moved} of {n_exams} positions")
    print(f"OK: {len(ref_objects)} datasets equal for all {n_exams} exams matched by exam_id")
    return 0


def _prefix_lengths(f: h5py.File, n_exams: int) -> dict[str, int]:
    n_graphs = int(np.searchsorted(f["graph_exam_index"][:], n_exams))
    return {
        "exam": n_exams,
        "graph": n_graphs,
        "graph_ptr": n_graphs + 1,
        "node": int(f["graph_node_ptr"][n_graphs]),
        "edge": int(f["graph_edge_ptr"][n_graphs]),
    }


def _kind(name: str) -> str:
    if name in ("graph_node_ptr", "graph_edge_ptr"):
        return "graph_ptr"
    return name.split("_", 1)[0]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--exams", type=int, default=None, help="Compare only the first N exams.")
    parser.add_argument(
        "--by-exam-id", action="store_true", help="Match exams by exam_id, not by position."
    )
    args = parser.parse_args(argv)
    if args.by_exam_id:
        return _main_by_exam(args)

    with h5py.File(args.reference, "r") as ref, h5py.File(args.candidate, "r") as new:
        ref_objects, new_objects = _objects(ref), _objects(new)
        if ref_objects != new_objects:
            sys.exit(
                f"FAIL objects differ: {sorted(set(ref_objects.items()) ^ set(new_objects.items()))}"
            )
        build_only = [] if args.exams is not None else _compare_attrs("", ref.attrs, new.attrs)
        prefix = None
        if args.exams is not None:
            prefix = _prefix_lengths(ref, args.exams)
            if prefix != _prefix_lengths(new, args.exams):
                sys.exit(
                    f"FAIL prefix lengths differ: {prefix} != {_prefix_lengths(new, args.exams)}"
                )
        blocks = []
        for name, kind in sorted(ref_objects.items()):
            if kind == "Group":
                continue
            a, b = ref[name], new[name]
            if a.dtype != b.dtype or h5py.check_string_dtype(a.dtype) != h5py.check_string_dtype(
                b.dtype
            ):
                sys.exit(f"FAIL {name}: dtype {a.dtype} != {b.dtype}")
            axis = 1 if name == "edge_index" else 0
            if prefix is None:
                if a.shape != b.shape:
                    sys.exit(f"FAIL {name}: shape {a.shape} != {b.shape}")
                build_only += _compare_attrs(name, a.attrs, b.attrs)
                length = a.shape[axis]
            else:
                length = prefix[_kind(name)]
            per_row = max(1, int(np.prod(a.shape)) // max(1, a.shape[axis]))
            step = max(1, BLOCK_ELEMENTS // per_row)
            blocks += [(name, axis, lo, min(lo + step, length)) for lo in range(0, length, step)]

    n_datasets = sum(kind == "Dataset" for kind in ref_objects.values())
    print(
        f"comparing {n_datasets} datasets in {len(blocks)} blocks with {args.workers} workers",
        flush=True,
    )
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = [
            pool.submit(_compare_block, str(args.reference), str(args.candidate), *block)
            for block in blocks
        ]
        for job in jobs:
            failure = job.result()
            if failure is not None:
                pool.shutdown(cancel_futures=True)
                sys.exit(failure)

    for line in build_only:
        print(f"build attribute differs: {line}")
    scope = "all exams" if prefix is None else f"first {args.exams} exams"
    print(f"OK: {n_datasets} datasets, {len(blocks)} blocks equal over {scope}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
