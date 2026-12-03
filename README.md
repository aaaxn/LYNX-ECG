# LYNX-ECG

Code for *Accurate and Auditable ECG Classification via Visibility Graph Neural Networks* (Xavier et al., under review).

![LYNX-ECG pipeline. (a) Each beat of a 12-lead ECG keeps its turning points, which form a natural visibility graph. (b) A GINE encoder embeds each beat graph, a GATv2 encoder and attention pooling combine the beats of each lead, and attention over the 12 leads feeds an MLP head with six outputs.](assets/lynx_ecg_pipeline.png)

LYNX-ECG (Lead-level visibilitY Networks for eXplainable ECG) classifies a 12-lead ECG into six labels: 1dAVb, RBBB, LBBB, SB, AF, and ST. It turns each heartbeat into a sparse visibility graph of timestamped turning points and reads the graphs with a hierarchical graph neural network. On CODE-Test the model reaches a macro F1 score of 0.889 ± 0.004 over three seeds, higher than five retrained baselines including ECGFounder. On the external PTB-XL cohort it reaches 0.730 ± 0.001. Its CODE100 graphs need 164.6 GB of HDF5 storage, which is 14% of the 1,175.6 GB that graphs of every sample need. Every node keeps its time stamp, so the paper deletes waveform regions, changes beat timing, and removes leads, then scores the exam again. For the three conduction labels, the clinically expected region has the largest Shapley contribution in 220 of 238 correct deletion verdicts (92.4%).

This repository contains the dataset pipeline, the model, the training and evaluation commands, and the explanation analyses that the paper reports. It contains no ECG data and no trained weights. The paper retrains each baseline from its own public code, so the baselines are not part of this repository.

## Method

**Graph construction.** A fourth-order zero-phase Butterworth filter keeps 0.5 to 40 Hz. The pipeline resamples the signal to 300 Hz when needed and divides it by the median across leads of the 95th-percentile amplitude. A polarity-aware NeuroKit2 detector finds R peaks in each lead, and beats end at the midpoints between consecutive R peaks. In each beat, the nodes are the local extrema of a 40 Hz low-passed copy, the R peak, and the two beat endpoints. The gap rule inserts evenly spaced support nodes until no two consecutive nodes are more than 80 ms apart. Natural visibility joins two nodes when every node between them lies below the line that joins them. Edges point forward in time. A node stores its amplitude and its time within the beat. An edge stores the time difference and the amplitude difference.

**Model.** A three-layer GINE encoder with hidden width 128 maps each beat graph to one embedding. A two-layer, four-head GATv2 encoder exchanges information between adjacent beats of the same lead, and gated attention pools the beats into one embedding per lead. Softmax attention over the available leads gives the exam embedding. The graph has no edges between leads, so lead embeddings combine only in this last pooling step. A two-layer MLP head returns six logits. The model has 327,371 trainable parameters.

**Training.** By default, each epoch uses every training exam once, at its natural class prevalence. Dynamic sampling is an option: with `"sampling": {"mode": "dynamic_pos_neg", "n_neg": N}` in the training config, each epoch uses every positive training exam and a new sample of N negative exams, drawn without replacement. The loss is binary cross-entropy. Each run selects one named split of CODE100. `split_paper` and `split_patient_free` read a split file that assigns each exam to training, validation, or test. `split_normal` draws 80% training, 10% validation, and 10% test exams at random, by exam, with the seed of the run. After each epoch, every class gets the threshold that maximizes its F1 on the validation split, and the checkpoint with the best validation macro F1 keeps these thresholds. Every reported F1, precision, and recall uses the validation thresholds of its checkpoint.

**Explanation audits.** Integrated Gradients attributes a class logit to node features and reports the lift of each region. Structural deletion removes the nodes of the delineated PR, QRS, and T regions and links the last remaining node before each deleted region to the first remaining node after it, so each beat graph stays connected. Exact Shapley values split the score drop among the regions. Timing interventions shuffle, equalize, or rescale the beats of an exam. An exact decomposition over the 12 leads gives the Shapley value of each lead.

## Repository layout

| Path | Contents |
|---|---|
| `src/dataset/` | Preprocessing, R peaks, beats, node reduction, visibility graphs, HDF5 writer, and quality checks |
| `src/models/` | GINE beat encoder, GATv2 beat-sequence encoder, pooling, and classification head |
| `src/training/` | Graph loading, split files, training loop, evaluation, threshold tuning, and metrics |
| `src/explain/` | Integrated Gradients, delineation, region deletion, and exact Shapley games |
| `src/config/` | Pydantic schemas for dataset and training configs |
| `src/cli/` | Console commands `dataset`, `dataset-qa`, `train`, `evaluate`, and `delineation-qc` |
| `src/ecg_artifact_io/`, `src/ecg_checkpoint_io/`, `src/ecg_paired_predictions/` | Readers and writers for artifacts, checkpoints, and paired prediction files |
| `configs/dataset/`, `configs/train/`, `configs/explain/` | Dataset, training, and explanation configs of the paper, and the smoke configs |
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

This check builds 200 PTB-XL exams with the paper preprocessing and trains the paper architecture for two epochs on a CPU. It needs PTB-XL under `ECG_DATASETS_ROOT`. On a 64-core workstation it takes about 20 seconds.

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

Each smoke test skips when its files are absent. The build test and the loader tests read PTB-XL under `ECG_DATASETS_ROOT`. The loader tests and the band-pass filter test also read the CODE-15 packs. The one-epoch training test reads the HDF5 file from the quick check.

## Training and evaluation

The `--help` text of each workflow lists its inputs. Build the datasets first, because the training presets read them from `graph_datasets/`.

### Splits

The `split` field of a preset selects one of three splits of CODE100, and `--split` overrides it:

- `split_paper` reads `splits/code100.csv`, the 2% patient-hash split of the paper runs. `scripts/dataset/write_patient_hash_split.py --val-fraction 0.02 --seed 42` writes it.
- `split_patient_free` reads `splits/code_v2/splits.csv.gz`, a 90/5/5 split by patient with `train`, `val`, and `test` rows. [splits/code_v2/README.md](splits/code_v2/README.md) describes the file.
- `split_normal` draws 80/10/10 train/val/test exams at random, by exam, with the seed of the run. It does not consider patients.

```bash
uv run train --config configs/train/code100_tp.json --seed 55
uv run train --config configs/train/code100_tp.json --split split_patient_free --seed 55
uv run train --config configs/train/code100_tp.json --split split_normal --seed 55
```

Each run writes to `results/<run_name>_<split>_s<seed>/`. The first line writes to `results/code100_tp_split_paper_s55/`.

`split_paths` in the preset gives the file of each file split: a CSV, plain or gzip, with the columns `exam_id` and `split`. Each row puts one exam in `train`, `val`, or `test`. The `test` rows are optional, and other columns are not read. Exams that the file does not list are not used. Exams of the file that graph quality control removed are skipped, and `run_summary.json` counts them for each part. A patient with exams in two parts of a file split, or a class with no `val` positive in any split, stops the run.

Each checkpoint keeps the split of its run, and `evaluate` does not score a `train` or `val` exam of that split. `evaluate --test-part` scores the held-out part of the split on the training HDF5: the `test` rows of the split file, or the 10% test draw of `split_normal`. `evaluate --exam-ids` scores a list of held-out exams, for a split file without `test` rows or for a subset of the test part. The check knows the training HDF5 by its exam IDs in file order, so it does not recognize a reordered or filtered copy. A checkpoint from before this record scores a whole file with no check and refuses `--exam-ids` and `--test-part`.

### Runs on `split_patient_free`

`configs/train/code100_tp_e32.json` is the config of the runs on `split_patient_free`. It has the model and the optimizer settings of `code100_tp.json`, natural sampling, binary cross-entropy, batch size 128, and 32 epochs. The runs use the seeds 0 to 4. After each epoch, each class gets the threshold that maximizes its F1 on the `val` exams. `best_f1_val.pt` is the checkpoint of the epoch with the best validation macro F1 at these thresholds, and it stores them. `evaluate` applies the stored thresholds by default, so no test exam selects a threshold or a checkpoint.

```bash
CODE100=graph_datasets/code100/code100__turning_points__40hz-original-mgap80ms__wfdb__bp0p5-40hz-o4__resample-300hz__norm-p95med__natural__leads-0-1-2-3-4-5-6-7-8-9-10-11.h5
CODETEST=graph_datasets/codetest/codetest__turning_points__40hz-original-mgap80ms__raw_400hz__bp0p5-40hz-o4__resample-300hz__norm-p95med__natural__leads-0-1-2-3-4-5-6-7-8-9-10-11.h5
RUN=results/code100_tp_e32_split_patient_free_s0

uv run train --config configs/train/code100_tp_e32.json --seed 0
uv run evaluate --ckpt "$RUN/best_f1_val.pt" --dataset "$CODE100" --test-part --output "$RUN/test_part.json"
uv run evaluate --ckpt "$RUN/best_f1_val.pt" --dataset "$CODETEST" --output "$RUN/codetest.json"
bash scripts/evaluation/eval_ptbxl_code6.sh "$RUN/best_f1_val.pt"
```

`train` prints the number of exams in each part, and it also scores CODE-Test once with `best_f1_val.pt` after the last epoch. The PTB-XL script writes its JSON report to `reports/ptbxl_code6_eval/`. On our CODE100 graph file, which holds 2,317,400 exams, the split gives 2,078,452 train, 115,817 val, and 115,534 test exams. 711 exams of the split file have no graph in that file (647 train, 35 val, and 29 test), so no run trains on them or scores them.

### Paper results

The paper runs used `split_paper`, dynamic sampling with 220,514 negative exams per epoch, and the fixed threshold 0.5 for checkpoint selection and for every score. Commit `6671665` of this repository holds the code of those runs. The current code always selects the checkpoint at the validation thresholds, so only that commit repeats the paper protocol. In the current code, `"sampling": {"mode": "dynamic_pos_neg", "n_neg": 220514}` in a training config selects dynamic sampling, and `evaluate --threshold-mode fixed --threshold 0.5` scores at 0.5. Each result covers the seeds 55, 1111, and 55555. Run each training config once per seed with `--seed`.

| Paper result | Configs | Workflow |
|---|---|---|
| Table 1, Extended Data Table 1 | `configs/train/code100_tp.json` | `train`, `eval_ptbxl_code6.sh` |
| Table 2 (node selection) | `configs/train/code100_{uniform_k30,all_points}.json` | `train` |
| Extended Data Table 2 (topology, edge attributes) | `configs/train/code100_tp_topology2x2_*.json` | `train` |
| Supplementary Note 6 (message direction) | `configs/train/code100_tp_symmetrized.json` | `export_graph_prediction_cohort.py`, `paired_bootstrap_models.py` |
| Fig. 3a, Extended Data Table 3 | Main-model checkpoints | `ig_region_lift.py` |
| Fig. 3b | `configs/explain/codetest_region_delineation_qc.json` | `delineation-qc`, `prominence_availability_shapley.py`, `prominence_availability_analysis.py` |
| Extended Data Table 4 | `configs/explain/codetest_region_delineation_qc.json` | `prominence_support_factorial.py` |
| Fig. 4, Supplementary Tables 10 and 12 to 14 | `configs/explain/codetest_region_delineation_qc.json` | `rhythm_lead_audit.py`, `rhythm_lead_summary.py` |
| Supplementary Note 7 (efficiency) | `configs/train/code100_tp.json` | `efficiency_eval.py`, `benchmark_training.py` |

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
