# Workflows

`scripts/` holds command-line workflows for LYNX v3. Shared logic lives in `src/`. Run a Python workflow from the repository root:

```bash
uv run python scripts/<area>/<name>.py --help
```

| Workflow | Role |
|---|---|
| `dataset/build_ablation_datasets.py` | Build standalone stored-edge ablation graph HDF5s (`turning_points`, `uniform`, `all_points`) for storage comparisons. |
| `dataset/compare_h5.py` | Compare two `compact_nodes_v2` graph HDF5 files value by value and fail on the first difference. |
| `dataset/pack_code100.py` | Pack CODE-100 WFDB records into one directory that the build reads fast. |
| `dataset/pack_codetest.py` | Pack the public CODE-Test release into the HDF5 the loaders read. |
| `dataset/write_patient_hash_split.py` | Write a patient-hash train/val split CSV for a graph HDF5. |
| `evaluation/eval_ptbxl_code6.sh` | Score LYNX v3 checkpoints on PTB-XL Strict-SCP with stored val-tuned thresholds. |
| `evaluation/efficiency_eval.py` | Count parameters and measure graph reduction, latency, memory, and FLOPs. |
| `evaluation/export_graph_prediction_cohort.py` | Export aligned LYNX-ECG predictions and stored val-tuned thresholds. |
| `evaluation/paired_bootstrap_models.py` | Compare models on the same exams with a paired exam bootstrap. |
| `explain/explain_v3.py` | Run native LYNX v3 explainability (attention, IG, time-vs-amp IG, delineated/fixed region Shapley, rhythm and fixed-HR segment sweeps, 12-lead Shapley and territory interactions, attention faithfulness, and mechanistic pathway ablations across seeds). |
| `training/benchmark_training.py` | Measure loader, step, end-to-end, and evaluation throughput. |

Generated reports stay out of git.
