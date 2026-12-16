# LYNX-ECG

Code for *Accurate and Auditable ECG Classification via Visibility Graph Neural Networks* (Xavier et al., under review).

![LYNX-ECG pipeline. (a) Each beat of a 12-lead ECG keeps its key points, which form a visibility graph. (b) A beat encoder embeds each beat graph, a beat transformer and attention pooling combine the beats of each lead, and a lead transformer with class queries feeds a shared MLP head with six outputs.](assets/lynx_ecg_pipeline.png)

LYNX-ECG (Lead-level visibilitY Networks for eXplainable ECG) classifies a 12-lead ECG into six labels: 1dAVb, RBBB, LBBB, SB, AF, and ST. It turns each heartbeat into a sparse visibility graph of timestamped key points and reads the graphs with `LynxECGModel`. On `split_patient_free`, **LYNX v3** (`BeatGraphGPS`, 15.6 GB CODE100 node-only HDF5, 1,211,243 parameters) reaches 5-seed macro F1 of 0.890 ± 0.005 on CODE-Test, 0.7487 ± 0.0011 on the held-out CODE test split, and 0.7880 ± 0.0020 on external PTB-XL with cyclic IPW (and 0.886 ± 0.011 / 0.7484 ± 0.0011 / 0.7862 ± 0.0043 with natural sampling). The original **LYNX v1** (GATv2, 327k parameters) code and training presets are preserved on branch `archive/lynx-v1`. Every node keeps its timestamp, so explanation audits can delete waveform regions, edit beat timing, and remove leads, then score the exam again.

This repository contains the dataset pipeline, `LynxECGModel`, the training and evaluation commands, and the explanation analyses. It contains no ECG data and no trained weights.

## Method

**Graph construction.** A fourth-order zero-phase Butterworth filter keeps 0.5 to 40 Hz. The pipeline resamples the signal to 300 Hz when needed and divides it by the median across leads of the 95th-percentile amplitude. Two node-reduction pipelines are supported:

- **Compact VW-PIP (`compact_nodes_v2`, default, 15.6 GB for CODE100):** Global 3D VCG R-peak detection aligns beats across all 12 leads with a symmetric 50%/50% beat window around each R peak in the canonical presets (`post_r_fraction = 0.5`, schema default `0.55`). Hybrid Visvalingam-Whyatt / PIP reduction keeps up to 20 anchored key points per beat (`R`, `P`, `T`, max, min) and writes only quantized `(t, y)` coordinates to HDF5. Upper and lower natural visibility graphs (Dual-NVG) are reconstructed on the fly in exact integer arithmetic during data loading.
- **Turning points (`turning_points`, 164.6 GB for CODE100):** Per-lead polarity-aware NeuroKit2 R-peak detection with local extrema of a 40 Hz low-passed copy, an 80 ms gap rule, and stored forward visibility edges.

**Model (`LynxECGModel`).** Phase 1 encodes each beat graph with either a three-layer `BeatGraphGPS` (parallel local `GINE` plus continuous-time RoPE intra-beat attention with Dual-NVG pairwise biases, **LYNX v3**) or a three-layer `GINE` encoder (**LYNX v2**), followed by `RegionalReadout` (window pools over early-PR, PR, QRS, and ST-T plus attention and max pools). Phase 2 (`BeatLeadTransformer`) runs a two-layer QK-norm transformer across the beats of each lead with beat timing inputs, attention pooling per lead, optional injection of 8 exam-level global rhythm statistics, and a one-layer QK-norm transformer across the 12 leads. Phase 3 (`ClassQueryPool`) uses one learned query per class over the 12 lead tokens feeding a shared MLP head. LYNX v3 has 1,211,243 trainable parameters (LYNX v2 has 777,775).

**Training.** By default, each epoch uses every training exam once at its natural class prevalence. Dynamic sampling is an option: `"sampling": {"mode": "dynamic_pos_neg", "n_neg": N}` uses every positive exam and `N` negatives per epoch; setting `"cyclic_ipw": true` visits negatives in a deterministic ring buffer and weights negative losses by inverse inclusion probability so the expected gradient stays unbiased at natural class prevalence. Each run selects one named split of CODE100 (`split_paper`, `split_patient_free`, or `split_normal`). After each epoch, every class gets the threshold that maximizes its F1 on the validation split, and the checkpoint with the best validation macro F1 keeps these thresholds. Every reported F1, precision, and recall uses the validation thresholds of its checkpoint.

**Explanation audits.** Integrated Gradients attributes a class logit to node features and reports the lift of each region. Structural deletion removes the nodes of the delineated PR, QRS, and T regions and links the last remaining node before each deleted region to the first remaining node after it, so each beat graph stays connected. Exact Shapley values split the score drop among the regions. Timing interventions shuffle, equalize, or rescale the beats of an exam. An exact decomposition over the 12 leads gives the Shapley value of each lead.

## Repository layout

| Path | Contents |
|---|---|
| `src/dataset/` | Preprocessing, 3D VCG and NeuroKit R peaks, VW-PIP and turning-point reduction, exact-integer Dual-NVG, HDF5 writer, and QA |
| `src/models/` | `LynxECGModel`, `BeatGraphGPS` and `GINE` beat encoders (with Triton kernels), `RegionalReadout`, `BeatLeadTransformer`, and `ClassQueryPool` |
| `src/training/` | Graph and compact-v2 loading, split files, cyclic IPW sampling, training loop, evaluation, threshold tuning, and metrics |
| `src/explain/` | Integrated Gradients, delineation, region deletion, and exact Shapley games |
| `src/config/` | Pydantic schemas for dataset and training configs |
| `src/cli/` | Console commands `dataset`, `dataset-qa`, `train`, `evaluate`, and `delineation-qc` |
| `src/ecg_artifact_io/`, `src/ecg_checkpoint_io/`, `src/ecg_paired_predictions/` | Readers and writers for artifacts, checkpoints, and paired prediction files |
| `configs/dataset/`, `configs/train/`, `configs/explain/` | Dataset configs (including `configs/dataset/vw_pip/`), LYNX v2 and LYNX v3 training presets, explanation configs, and smoke configs |
| `scripts/` | Evaluation, explanation, and benchmark workflows. See [scripts/README.md](scripts/README.md). |
| `tests/` | Unit and integration tests, and opt-in `smoke` tests on real data and `gpu` tests that need CUDA |
| `assets/` | The pipeline figure of this README |

## Installation

Install [uv](https://docs.astral.sh/uv/) and run this command from the repository root.

```bash
uv sync --python 3.12
```

The project needs Python 3.12. On Linux x86_64 the lock file pins PyTorch 2.11 with CUDA 13.0 wheels, and PyTorch Geometric with matching `pyg-lib`, `torch-scatter`, and `torch-sparse` wheels from data.pyg.org. On macOS it pins the PyTorch 2.11 wheel. The project declares no PyTorch dependency for other platforms. Full-size training needs a CUDA GPU. The quick check below runs on a CPU.

## Data

The repository holds no ECG data. Set `ECG_DATASETS_ROOT` to the directory that holds the raw datasets.

```bash
export ECG_DATASETS_ROOT=/path/to/ecg_datasets
```

| Dataset | Role | Access | Source | Path under `$ECG_DATASETS_ROOT` |
|---|---|---|---|---|
| CODE (CODE100) | Training and validation, 2,317,400 exams after quality control, divided by the split of the run | Restricted | [SciLifeLab 10.17044/scilifelab.15169716](https://doi.org/10.17044/scilifelab.15169716) | `code100/` with `annotations.csv` and the `S<XXX>0000/` WFDB folders |
| CODE-Test | Test, 827 exams | Open | [Zenodo 10.5281/zenodo.3625006](https://doi.org/10.5281/zenodo.3625006) | `code15/codetest_raw.hdf5`, made with `scripts/dataset/pack_codetest.py` |
| PTB-XL 1.0.3 | External test, 21,799 exams | Open | [PhysioNet 10.13026/kfzx-aw45](https://doi.org/10.13026/kfzx-aw45) | `ptbxl/physionet.org/files/ptb-xl/1.0.3/` |

The Telehealth Network of Minas Gerais recorded the CODE exams. Researchers at educational or research institutions request access through the SciLifeLab record. The request gives the name of the principal investigator, the host organization, contact details, and the scientific purpose. The Network reviews each request, restricts use to non-commercial research, and grants access after the requester signs a data use agreement. This repository does not redistribute CODE waveforms.

PTB-XL labels follow the exact SCP-ECG codes 1AVB, CRBBB, CLBBB, SBRAD, AFIB, and STACH. The CODE100 loader reads the first record of each annotated exam at the rate of its header (300 Hz for most exams, 600 Hz or 500 Hz for the others), and the build resamples every record to 300 Hz. It skips an exam when its record is missing.

Pack CODE-Test after you download and extract its release. The release directory holds `ecg_tracings.hdf5`, `attributes.csv`, and `annotations/gold_standard.csv`.

```bash
uv run python scripts/dataset/pack_codetest.py \
    --release-dir /path/to/codetest/data \
    --output "$ECG_DATASETS_ROOT/code15/codetest_raw.hdf5"
```

## Quick check

This check builds 200 PTB-XL exams with turning-points preprocessing and trains `LynxECGModel` for two epochs on a CPU. It needs PTB-XL under `ECG_DATASETS_ROOT`. On a 64-core workstation it takes about 20 seconds.

```bash
H5=graph_datasets/ptbxl/ptbxl__turning_points__40hz-original-mgap80ms__500hz__code6strict__bp0p5-40hz-o4__resample-300hz__norm-p95med__natural__leads-0-1-2-3-4-5-6-7-8-9-10-11__limit-200.h5
uv run dataset --config configs/dataset/smoke/ptbxl_tp_smoke_200.json
uv run python scripts/dataset/write_patient_hash_split.py --dataset "$H5" \
    --val-fraction 0.2 --seed 9 --output splits/ptbxl_smoke.csv
uv run train --config configs/train/smoke/ptbxl_tp_smoke.json --device cpu
```

The build writes the HDF5 file to `graph_datasets/` only after dataset QA passes on it. Run `uv run dataset-qa --h5 "$H5"` to check a file again later. Training writes `best_f1_val.pt` and `history.json` to `results/ptbxl_tp_smoke_split_paper_s55/`, together with other run files. The preset has no test set, because every exam of the 200-exam file is a train or val exam. The smoke run trains on 200 exams, so its metrics only show that the pipeline runs. Seed 9 puts at least one positive exam of every class in its validation split, which threshold tuning needs.

Run the test suites with these commands.

```bash
uv run pytest
uv run ruff check .
uv run ruff format --check .
uv run ty check
uv run pytest -m smoke
```

`uv run pytest` hides every GPU, so the default selection runs on a CPU. The tests marked `gpu` need CUDA. Run them with `GPU_INDEX=0 uv run pytest -m gpu`, because `tests/conftest.py` hides GPUs unless `GPU_INDEX` is set.

Each smoke test that reads `ECG_DATASETS_ROOT` fails when the variable is not set. A smoke test skips when one of its files is absent. The build test and the loader tests read PTB-XL under `ECG_DATASETS_ROOT`. The loader tests and the band-pass filter test also read the CODE-15 packs. The one-epoch training test reads the HDF5 file from the quick check.

## Training and evaluation

The `--help` text of each workflow lists its inputs. Build the datasets first, because the training presets read them from `graph_datasets/`.

### Splits

The `split` field of a preset selects one of three splits of CODE100, and `--split` overrides it:

- `split_paper` reads `splits/code100.csv`, the 2% patient-hash split of the paper runs. `scripts/dataset/write_patient_hash_split.py --val-fraction 0.02 --seed 42` writes it.
- `split_patient_free` reads `splits/code_v2/splits.csv.gz`, a 90/5/5 split by patient with `train`, `val`, and `test` rows. [splits/code_v2/README.md](splits/code_v2/README.md) describes the file.
- `split_normal` draws 80/10/10 train/val/test exams at random, by exam, with the seed of the run. It does not consider patients.

```bash
uv run train --config configs/train/code100_lynx_v3_cyclic_ipw.json
uv run train --config configs/train/code100_lynx_v3_natural.json --seed 1
uv run train --config configs/train/code100_lynx_v2.json --split split_normal
```

Each run writes to `results/<run_name>_<split>_s<seed>/`. The first line uses `split_patient_free` and seed 0, writing to `results/code100_lynx_v3_cyclic_ipw_split_patient_free_s0/`. The LYNX v1 GATv2 paper runs used `split_paper` and the `code100_tp.json` preset preserved on branch `archive/lynx-v1` (see "Paper results").

`split_paths` in the preset gives the file of each file split: a CSV, plain or gzip, with the columns `exam_id` and `split`. Each row puts one exam in `train`, `val`, or `test`. The `test` rows are optional, and other columns are not read. Exams that the file does not list are not used. Exams of the file that graph quality control removed are skipped, and `run_summary.json` counts them for each part. A patient with exams in two parts of a file split, or a class with no `val` positive in any split, stops the run.

Every split selects exams by exam ID, never by row. Two training HDF5 files with the same exams in another row order give the same parts and, for one seed, the same train batches. The train order follows exam ID order, with integer IDs sorted by value, so `shuffle_block_exams` reads close rows when the file stores its exams in that order.

Each checkpoint keeps the split of its run, and `evaluate` does not score a `train` or `val` exam of that split. `evaluate --test-part` scores the held-out part of the split on the training HDF5: the `test` rows of the split file, or the 10% test draw of `split_normal`. `evaluate --exam-ids` scores a list of held-out exams, for a split file without `test` rows or for a subset of the test part. The check knows the training HDF5 by its set of exam IDs, so it recognizes a copy with another row order, but not a filtered copy. A checkpoint from before this record scores a whole file with no check and refuses `--exam-ids` and `--test-part`.

### Runs on `split_patient_free`

The **LYNX v3** (`BeatGraphGPS` + `compact_nodes_v2`) presets are `configs/train/code100_lynx_v3_cyclic_ipw.json` (14 epochs, cyclic IPW with `n_neg = 266,102`) and `configs/train/code100_lynx_v3_natural.json` (10 epochs, natural sampling). Build their 15.6 GB compact datasets from `configs/dataset/vw_pip/code100_vw_pip_k20_p3_l2_compact_v2_bp05_40_norm.json`, `configs/dataset/vw_pip/codetest_vw_pip_k20_p3_l2_compact_v2_bp05_40_norm.json`, and `configs/dataset/vw_pip/ptbxl_vw_pip_k20_p3_l2_compact_v2_bp05_40_norm_code6strict.json`.

| Arm (5 seeds, `split_patient_free`) | CODE-Test F1 | CODE-Test PR-AUC | Test part F1 | PTB-XL F1 |
|---|---|---|---|---|
| LYNX v3 + cyclic IPW (`configs/train/code100_lynx_v3_cyclic_ipw.json`) | .890 (.005) | .965 (.003) | .7487 (.0011) | .7880 (.0020) |
| LYNX v3 + natural (`configs/train/code100_lynx_v3_natural.json`) | .886 (.011) | .966 (.003) | .7484 (.0011) | .7862 (.0043) |

`configs/train/code100_lynx_v2.json` is the turning-points **LYNX v2** preset on `split_patient_free`. Its model uses a three-layer GINE beat encoder with `RegionalReadout` (PR, QRS, ST-T, attention, and max pools), `BeatLeadTransformer`, and `ClassQueryPool` (777,775 parameters). It trains with natural sampling, binary cross-entropy, batch size 128, 16 epochs, a cosine learning rate schedule with 0.3 warmup epochs, and an exponential moving average of the weights (decay 0.999), which validation and the checkpoints use. The preset sets seed 0, and the runs below use seeds 0 to 4. After each epoch, each class gets the threshold that maximizes its F1 on the `val` exams. `best_f1_val.pt` is the checkpoint of the epoch with the best validation macro F1 at these thresholds, and it stores them. `evaluate` applies the stored thresholds by default, so within a run no test exam selects a threshold or a checkpoint.

```bash
CODE100=graph_datasets/code100/code100__turning_points__40hz-original-mgap80ms__wfdb__bp0p5-40hz-o4__resample-300hz__norm-p95med__natural__leads-0-1-2-3-4-5-6-7-8-9-10-11.h5
CODETEST=graph_datasets/codetest/codetest__turning_points__40hz-original-mgap80ms__raw_400hz__bp0p5-40hz-o4__resample-300hz__norm-p95med__natural__leads-0-1-2-3-4-5-6-7-8-9-10-11.h5
RUN=results/code100_lynx_v2_split_patient_free_s0

uv run train --config configs/train/code100_lynx_v2.json
uv run evaluate --ckpt "$RUN/best_f1_val.pt" --dataset "$CODE100" --test-part --output "$RUN/test_part.json"
uv run evaluate --ckpt "$RUN/best_f1_val.pt" --dataset "$CODETEST" --output "$RUN/codetest.json"
bash scripts/evaluation/eval_ptbxl_code6.sh "$RUN/best_f1_val.pt"
```

`train` prints the number of exams in each part, and it also scores CODE-Test once with `best_f1_val.pt` after the last epoch. The PTB-XL script writes its JSON report to `reports/ptbxl_code6_eval/`. On our CODE100 graph file, which holds 2,317,400 exams, the split gives 2,078,452 train, 115,817 val, and 115,534 test exams. 711 exams of the split file have no graph in that file (647 train, 35 val, and 29 test), so no run trains on them or scores them.

The reported LYNX v2 model is `results/code100_lynx_v2_split_patient_free_s0/best_f1_val.pt`: the seed-0 run of this preset, scored with the validation thresholds that it stores. Artur Xavier picked seed 0 among the five seeds of the table below. It has the highest CODE-Test macro F1 of the five (.8918 against a mean of .8733). CODE-Test took part in this pick, so .8918 is the best of five draws, and a new seed of the preset is expected to score lower. The mean of the five seeds is the estimate for the preset.

The **LYNX v1** baseline arm (`code100_tp_e32.json`, preserved on branch `archive/lynx-v1`) used the 327,371-parameter GATv2 architecture with natural sampling, binary cross-entropy, batch size 128, a plateau learning rate schedule, and 32 epochs.

#### Five seeds (LYNX v2 vs LYNX v1)

Each LYNX v2 run scored its `best_f1_val.pt` once, after training, with the validation thresholds that the checkpoint stores. The LYNX v1 checkpoints were scored again at commit `7125ef7` for this table, with the same stored thresholds. On CODE-Test, the only set that training also scored, the two scorings agree for four seeds and differ for seed 4 (.8599 at training time, .8643 here). In these runs, no test set chose a threshold, an epoch, or a setting. Val F1 and val AUPRC are the values of the selected epoch. The test part is the `test` part of `split_patient_free` (115,534 exams).

| Arm | Seed | Best epoch | Val F1 | Val AUPRC | Test part F1 | CODE-Test F1 | PTB-XL F1 |
|---|---|---|---|---|---|---|---|
| LYNX v2 (`code100_lynx_v2.json`) | 0 | 12 | .7496 | .7463 | .7443 | .8918 | .7834 |
| LYNX v2 (`code100_lynx_v2.json`) | 1 | 9 | .7500 | .7437 | .7437 | .8752 | .7842 |
| LYNX v2 (`code100_lynx_v2.json`) | 2 | 10 | .7482 | .7449 | .7462 | .8667 | .7846 |
| LYNX v2 (`code100_lynx_v2.json`) | 3 | 14 | .7483 | .7440 | .7444 | .8734 | .7783 |
| LYNX v2 (`code100_lynx_v2.json`) | 4 | 11 | .7492 | .7453 | .7452 | .8595 | .7826 |
| LYNX v2 (`code100_lynx_v2.json`) | mean (sd) | | .7491 (.0008) | .7448 (.0011) | .7448 (.0010) | .8733 (.0121) | .7826 (.0026) |
| LYNX v1 (`code100_tp_e32.json`) | 0 | 28 | .7442 | .7353 | .7419 | .8533 | .7644 |
| LYNX v1 (`code100_tp_e32.json`) | 1 | 32 | .7427 | .7355 | .7398 | .8562 | .7669 |
| LYNX v1 (`code100_tp_e32.json`) | 2 | 30 | .7445 | .7380 | .7377 | .8487 | .7689 |
| LYNX v1 (`code100_tp_e32.json`) | 3 | 31 | .7426 | .7343 | .7404 | .8606 | .7658 |
| LYNX v1 (`code100_tp_e32.json`) | 4 | 26 | .7456 | .7358 | .7421 | .8643 | .7728 |
| LYNX v1 (`code100_tp_e32.json`) | mean (sd) | | .7439 (.0013) | .7358 (.0013) | .7404 (.0018) | .8566 (.0061) | .7678 (.0033) |

| | Val F1 | Val AUPRC | Test part F1 | CODE-Test F1 | PTB-XL F1 |
|---|---|---|---|---|---|
| LYNX v2 − LYNX v1 | +.0051 [+.0024, +.0079] | +.0091 [+.0050, +.0131] | +.0044 [+.0010, +.0077] | +.0167 [−.0202, +.0536] | +.0148 [+.0086, +.0211] |

The interval is a 95% interval for the difference of the two arm means. It counts two sources of variance: the seeds (the Welch term of the per-seed values) and the exams (the variance of the difference of means over paired resamples of the exams, which draw the same exams for all ten checkpoints). The two terms add, and the interval uses a t quantile with the Welch-Satterthwaite degrees of freedom (6 to 8). Five seeds are too few for a bootstrap over seeds, so the seed term uses the t distribution.

Read the table with these limits:

- LYNX v2 is higher on val, on the test part, and on PTB-XL, and each interval excludes zero. On CODE-Test the interval includes zero, so the difference is not resolved. CODE-Test has 827 exams, and its exam sampling alone gives a standard error of .014.
- The arms differ in more than the model: LYNX v2 trains for 16 epochs with a cosine schedule, 0.3 warmup epochs, and an exponential moving average of the weights (decay 0.999); LYNX v1 trains for 32 epochs with a plateau schedule, no warmup, and no moving average.
- The arms ran on different code and GPUs. Commit `97dd77a` trained and scored the LYNX v2 seeds on one RTX PRO 4500 Blackwell each. Commit `7125ef7` trained the LYNX v1 seeds on another machine, whose run files do not name the GPU model, and scored them again for this table. Both used bfloat16 autocast. At `97dd77a` the GINE beat encoder runs on the Triton kernels of `src/models/gine_block.py`; `7125ef7` has no such file and runs the PyTorch Geometric `GINEConv`. So the GINE kernel path is a second difference between the arms. The LYNX v2 seeds were trained and scored before commit `3195db3`: at `97dd77a`, under CUDA autocast, the Triton GINE kernels returned the beat encoder's output in bfloat16 and the regional readout ran on it (its window means and its attention pool), so its sums were rounded in an order that changed from run to run. `3195db3` casts that output to float32. (Its other fix, the node count that saturated above 256, does not touch the LYNX v2 seeds. 450 beat graphs of CODE-100 and 4 of PTB-XL have more than 256 nodes, but the regional readout counts the nodes of each R-peak window, and no window of those graphs holds more than 22 nodes.)
- GPU scoring under bfloat16 autocast does not repeat bit for bit. Three scorings of one LYNX v2 checkpoint changed 11 to 18 of 694,902 val decisions (at most .0002 macro F1), and 0 or 1 of 4,962 CODE-Test decisions (one decision is .0023 macro F1).
- Val chose the epoch and the thresholds in both arms, so the val values of both arms are optimistic in the same way.

### Paper results

The LYNX v1 GATv2 paper runs used `split_paper`, dynamic sampling with 220,514 negative exams per epoch, and the fixed threshold 0.5 for checkpoint selection and scoring. The LYNX v1 model code and training presets (`code100_tp.json`, `code100_uniform_k30.json`, `code100_all_points.json`, `code100_tp_topology2x2_*.json`, `code100_tp_symmetrized.json`, and `code100_tp_e32.json`) are archived on branch `archive/lynx-v1`; commit `6671665` holds the fixed-0.5 checkpoint selection protocol of those runs. Checkpoints from the LYNX v1 runs are not loaded by `LynxECGModel` on this branch.

The explanation and efficiency workflows remain on this branch:

| Result | Configs | Workflow |
|---|---|---|
| LYNX v1 tables (Table 1, Table 2, Extended Data Tables 1-2, Supplementary Note 6) | Presets on branch `archive/lynx-v1` | `train`, `eval_ptbxl_code6.sh`, `export_graph_prediction_cohort.py`, `paired_bootstrap_models.py` |
| Fig. 3a, Extended Data Table 3 | Main-model checkpoints | `ig_region_lift.py` |
| Fig. 3b | `configs/explain/codetest_region_delineation_qc.json` | `delineation-qc`, `prominence_availability_shapley.py`, `prominence_availability_analysis.py` |
| Extended Data Table 4 | `configs/explain/codetest_region_delineation_qc.json` | `prominence_support_factorial.py` |
| Fig. 4, Supplementary Tables 10 and 12 to 14 | `configs/explain/codetest_region_delineation_qc.json` | `explain_audit.py`, `rhythm_lead_summary.py` |
| Supplementary Note 7 (efficiency) | `configs/train/code100_lynx_v3_cyclic_ipw.json` (or `archive/lynx-v1` for v1) | `efficiency_eval.py`, `benchmark_training.py` |

A retrained model gives close but not identical numbers, because GPU training is not bit-reproducible.

## Citation

```bibtex
@unpublished{xavier2026lynxecg,
  title  = {Accurate and Auditable ECG Classification via Visibility Graph Neural Networks},
  author = {Xavier, Artur and Evangelista, Guilherme Henrique Gomes and Khan, Aitazaz and Ribeiro, Antonio Luiz Pinho and Zaki, Mohammed J. and Parthasarathy, Srinivasan and Meira Jr., Wagner},
  year   = {2026},
  note   = {Manuscript under review}
}
```

## License

The code uses the [MIT License](LICENSE). The ECG datasets keep their own licenses and access terms, which [Data](#data) describes.

## Contact

Send questions to the corresponding authors: Artur Xavier (arturxavier@dcc.ufmg.br), Srinivasan Parthasarathy (srini@cse.ohio-state.edu), and Wagner Meira Jr. (meira@dcc.ufmg.br).
