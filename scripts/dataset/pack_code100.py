"""Pack the CODE-100 ``_N1`` WFDB records into one directory that the build reads fast."""

from __future__ import annotations

import argparse
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from dataset.loaders.code100 import write_pack
from dataset.sources import resolve_source_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", required=True, type=Path, help="New pack directory.")
    parser.add_argument("--jobs", type=int, default=32, help="Worker processes.")
    parser.add_argument("--limit-exams", type=int, default=None)
    args = parser.parse_args()

    root = resolve_source_path("code100", "wfdb")
    exam_ids = pd.read_csv(root / "annotations.csv", usecols=["id_exam"])["id_exam"].tolist()
    exam_ids = exam_ids[: args.limit_exams]
    started = time.monotonic()
    context = multiprocessing.get_context("forkserver")
    with ProcessPoolExecutor(args.jobs, mp_context=context) as pool:
        packed = write_pack(root, exam_ids, args.output, pool.map)
    size = int(packed.nbytes.sum())
    print(
        f"packed {len(packed.exam_id)} of {len(exam_ids)} annotated exams, "
        f"{size / 1e9:.1f} GB, in {time.monotonic() - started:.1f} s"
    )


if __name__ == "__main__":
    main()
