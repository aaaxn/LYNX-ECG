# Workflows

`scripts/` holds command-line workflows for LYNX-ECG. Shared logic lives in `src/lynx_ecg/`. Run a Python workflow from the repository root:

```bash
uv run python scripts/<area>/<name>.py --help
```

| Workflow | Role |
|---|---|
| `dataset/build_ablation_datasets.py` | Build standalone stored-edge ablation graph HDF5s (`turning_points`, `uniform`, `all_points`) for storage comparisons. |
| `dataset/pack_code100.py` | Pack CODE-100 WFDB records into one directory that the build reads fast, with `uv run dataset --packed-source DIR`. |
| `dataset/pack_codetest.py` | Pack the public CODE-Test release into the HDF5 the loaders read. |
| `dataset/write_patient_hash_split.py` | Write a patient-hash train/val split CSV for a graph HDF5. |
| `evaluation/eval_ptbxl_code6.sh` | Score LYNX-ECG checkpoints on PTB-XL Strict-SCP with stored val-tuned thresholds. |
| `evaluation/efficiency_eval.py` | Count parameters and measure graph reduction, latency, memory, and FLOPs. |
| `evaluation/export_graph_prediction_cohort.py` | Export the predictions and validation thresholds of one model. Use one output file per model. |
| `evaluation/paired_bootstrap_models.py` | Compare two or more exported models on the same exams with a paired exam bootstrap. Pass `--cohort` once per model. |
| `explain/explain_model.py` | Explain predictions with ten analyses: attention, integrated gradients, time and amplitude gradients, Shapley values of PR/QRS/T and of the 12 leads, lead interactions, rhythm edits, segment edits, attention faithfulness, and pathway ablations. |

Generated reports stay out of git.
