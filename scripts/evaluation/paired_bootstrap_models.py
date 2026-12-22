"""Compare models on the same exams with paired bootstrap intervals."""

from __future__ import annotations

import argparse
from pathlib import Path

from lynx_ecg.evaluation.cohort import Cohort, combine_cohorts
from lynx_ecg.evaluation.compare import paired_bootstrap, summarize_seeds
from lynx_ecg.evaluation.metrics import PRIMARY_METRICS
from lynx_ecg.files import write_json_atomic


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cohort",
        action="append",
        required=True,
        type=Path,
        help="predictions of one model from export_graph_prediction_cohort.py; repeat per model",
    )
    parser.add_argument("--reference", required=True, help="the model that the others compare to")
    parser.add_argument("--n-bootstrap", type=int, default=2000)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.n_bootstrap < 1 or not 0 < args.alpha < 1:
        parser.error("--n-bootstrap must be at least 1 and --alpha between 0 and 1")

    cohort = combine_cohorts([Cohort.read(path) for path in args.cohort])
    if args.reference not in cohort.models or len(cohort.models) < 2:
        parser.error(f"--reference must be one of at least two models, got {cohort.models}")
    metrics = summarize_seeds(cohort)
    intervals = paired_bootstrap(
        cohort, args.reference, n_boot=args.n_bootstrap, alpha=args.alpha, seed=args.seed
    )
    report = {
        "dataset": cohort.dataset,
        "n_exams": len(cohort.ids),
        "labels": cohort.labels,
        "models": cohort.models,
        "seeds": cohort.seeds,
        "reference_model": args.reference,
        "estimand": "mean_seed(reference metric) - mean_seed(comparator metric)",
        "metric_keys": PRIMARY_METRICS,
        "bootstrap": {
            "n_resamples": args.n_bootstrap,
            "alpha": args.alpha,
            "seed": args.seed,
            "resampling_unit": "exam",
            "seed_resampling": False,
        },
        "model_metrics": metrics,
        "paired_differences": intervals,
    }
    write_json_atomic(args.output, report, overwrite=args.overwrite)
    for model in cohort.models:
        print(model, " ".join(f"{k}={v:.4f}" for k, v in metrics[model]["mean"].items()))
    for model, row in intervals.items():
        cells = (f"{k}={v['point']:+.4f} [{v['lo']:+.4f}, {v['hi']:+.4f}]" for k, v in row.items())
        print(f"{args.reference} - {model}:", " ".join(cells))


if __name__ == "__main__":
    main()
