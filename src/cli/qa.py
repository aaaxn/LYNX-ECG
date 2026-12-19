"""``dataset-qa`` CLI: check a built HDF5 against the dataset contract."""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Sequence
from pathlib import Path

from dataset.qa import validate_dataset


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="dataset-qa",
        description="Check a LYNX-ECG HDF5 against the current dataset contract.",
    )
    parser.add_argument("--h5", required=True, type=Path, help="Path to the HDF5 dataset.")
    parser.add_argument(
        "--workers",
        type=int,
        default=(
            len(os.sched_getaffinity(0))
            if hasattr(os, "sched_getaffinity")
            else (os.cpu_count() or 1)
        ),
        help="Processes for the per-graph checks (default: all available cores).",
    )
    args = parser.parse_args(argv)
    try:
        validate_dataset(args.h5, workers=args.workers)
    except ValueError as exc:
        print(f"QA failed: {exc}")
        return 1
    print(f"QA passed: {args.h5}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
