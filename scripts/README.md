# Workflows

`scripts/` holds the command-line workflows the paper uses. Shared logic lives in `src/`. Run a Python workflow from the repository root:

```bash
uv run python scripts/<area>/<name>.py --help
```

The `--help` text of each workflow lists its inputs. The README maps each paper result to its configs and workflows.

| Workflow | Role |
|---|---|
| `dataset/compare_h5.py` | Compare two graph HDF5 files value by value and fail on the first difference. |
| `dataset/pack_code100.py` | Pack the CODE-100 WFDB records into one directory that the build reads fast. |
| `dataset/pack_codetest.py` | Pack the public CODE-Test release into the HDF5 the loaders read. |
| `dataset/uncompress_graph_h5.py` | Copy a graph HDF5 without compression, so the loader workers skip LZF decoding. |
| `dataset/write_patient_hash_split.py` | Write the patient-hash train/val split of a graph HDF5 as a split file. |
| `evaluation/eval_ptbxl_code6.sh` | Score checkpoints on PTB-XL Strict-SCP with the val-tuned thresholds of each checkpoint. |
| `evaluation/efficiency_eval.py` | Count parameters and measure graph reduction, latency, memory, and FLOPs. |
| `evaluation/export_graph_prediction_cohort.py` | Export aligned LYNX-ECG predictions and the val-tuned thresholds of each checkpoint. |
| `evaluation/paired_bootstrap_models.py` | Compare models on the same exams with an exam bootstrap. |
| `explain/ig_region_lift.py` | Integrated Gradients lift in the expected and comparison regions. |
| `explain/prominence_availability_shapley.py` | Eight-state PR-QRS-T deletion game over every exam, under both availability rules. |
| `explain/prominence_availability_analysis.py` | Aggregate the three seeds into the regional verdicts. |
| `explain/prominence_support_factorial.py` | Compare delineated and fixed-window regions on the same beats. |
| `explain/explain_audit.py` | Timing, lead, regional, within-beat and chord interventions for LYNX v2/v3, with exact 12-lead Shapley values. |
| `explain/rhythm_lead_summary.py` | Aggregate the seeds of the explanation audit. |
| `training/benchmark_training.py` | Measure loader, step, end-to-end, and evaluation throughput. |

Generated reports stay out of git.
