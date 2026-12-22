"""Pack the CODE-100 ``_N1`` WFDB records into one directory that the build reads fast."""

from __future__ import annotations

import argparse
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from lynx_ecg.data.sources.code100 import write_pack
from lynx_ecg.data.variants import resolve_source_path


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--jobs", type=int, default=32)
    p.add_argument("--limit-exams", type=int, default=None)
    args = p.parse_args()
    root = resolve_source_path("code100", "wfdb")
    exam_ids = pd.read_csv(root / "annotations.csv", usecols=["id_exam"])["id_exam"].tolist()[
        : args.limit_exams
    ]
    started = time.monotonic()
    with ProcessPoolExecutor(
        args.jobs, mp_context=multiprocessing.get_context("forkserver")
    ) as pool:
        packed = write_pack(root, exam_ids, args.output, pool.map)
    print(
        f"packed {len(packed.data['exam_id'])} of {len(exam_ids)} annotated exams, "
        f"{int(packed.data['nbytes'].sum()) / 1e9:.1f} GB, in {time.monotonic() - started:.1f} s"
    )


if __name__ == "__main__":
    main()
