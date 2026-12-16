# LYNX-ECG

Code for *Accurate and Auditable ECG Classification via Visibility Graph Neural Networks* (Xavier et al., under review).

![LYNX-ECG end-to-end overview: 12-lead ECG to Dual-NVG beat graphs, three-phase Beat-Lead-Exam hierarchy, six arrhythmia logits, and auditable clinical outputs.](assets/lynx_overview.svg)

LYNX-ECG classifies 12-lead ECGs into six arrhythmias (1dAVb, RBBB, LBBB, SB, AF, ST) with native node, region, lead, and timing explainability. This `main` branch contains **LYNX v3** (`LynxECGModel`, 1,211,243 parameters, 15.6 GB node-only CODE100 HDF5). No ECG data or trained weights are included.

Earlier versions remain untouched on archive branches:
- `archive/lynx-v1`: LYNX v1 (GINE beat encoder, GATv2 beat-sequence encoder, 327k parameters) and its turning-points, uniform, and all-points configs.
- `archive/lynx-v2`: LYNX v2 (GINE beat encoder, Beat/Lead Transformer, ClassQueryPool, 778k parameters, turning-points HDF5, and delineation explainability).

## Pipeline

### 1. From 12-lead ECG to beat graphs

![LYNX-ECG dataset pipeline: filter and normalize 12 leads, align beats with global 3D VCG R-peaks, keep up to 20 anchored points per beat, store coordinates only (15.6 GB for CODE100 vs 102.0 GB annotated first-record WFDB, 121.7 GB uniform k=30, 164.6 GB turning points, and 1,175.6 GB all-points graphs), and rebuild upper and lower Dual-NVG edges on load.](assets/lynx_dataset_pipeline.svg)

Each recording goes through a fourth-order zero-phase Butterworth bandpass filter (0.5-40 Hz), resampling to 300 Hz, and amplitude normalization by the median per-lead 95th percentile. Global 3D VCG R-peak detection (Kors projection over I, II, and V1-V6) aligns beats across all 12 leads regardless of lead polarity, using a 50/50 split around each R peak (`post_r_fraction = 0.5`).

Inside each beat, Visvalingam-Whyatt (L2) plus three PIP refinement steps reduce the trace to at most 20 points while anchoring endpoints, R, min, max, P, and T. Only quantized `(t, y)` coordinates and beat spans are saved to disk (`compact_nodes_v2`, 15.6 GB for CODE100 compared with 102.0 GB for annotated first-record WFDB waveforms and the v1/v2 stored-edge builds at 121.7 GB for uniform k=30, 164.6 GB for turning points, and 1,175.6 GB for all-points graphs). During training and inference, the data loader reconstructs both the upper and lower Natural Visibility Graphs (Dual-NVG) in exact integer arithmetic so valleys like Q and S connect underneath tall R spikes. For standalone storage comparisons under v3's 3D-VCG beat segmentation and a compact `int16` edge layout, `scripts/dataset/build_ablation_datasets.py` builds `turning_points`, `uniform`, and `all_points` HDF5s (the v1/v2 archive branches hold the original stored-edge schema and per-lead turning-points pipeline).

### 2. Model architecture

![LYNX-ECG model architecture: Phase 1 BeatGraphGPS x3 and Regional readout, Phase 2 Beat Transformer x2 with attention pool and global rhythm injection, Phase 3 Lead Transformer x1 and ClassQueryPool producing six arrhythmia logits.](assets/lynx_model_architecture.svg)

The model processes each exam in three stages:
1. Beat stage: three `BeatGraphGPS` layers combine a local GINE branch over Dual-NVG edges with intra-beat self-attention using continuous-time RoPE and Dual-NVG pairwise biases. `RegionalReadout` pools four R-relative windows (Early PR, Normal PR, QRS, ST-T) plus attention and max pools into one beat vector.
2. Lead stage: beat vectors receive lead IDs and 11 timing features (RR intervals, local HR, beat span, polarity, boundary flags), pass through a two-layer Beat Transformer with time-gap bias, and pool into 12 lead tokens. Lead IDs and 8 exam-level global rhythm statistics are added before the final stage.
3. Exam stage: a one-layer Lead Transformer mixes the 12 leads, and `ClassQueryPool` uses six learned class queries over the present leads to feed a shared MLP and per-class linear heads.

Because every node keeps its timestamp relative to the R peak, `scripts/explain/explain_v3.py` computes attention weights, node Integrated Gradients with PR/QRS/T lift, joint time-vs-amplitude IG, exact 8-state PR-QRS-T deletion Shapley, rhythm and interval counterfactuals, and exact 12-lead Shapley directly on the v3 model.

### 3. Training and results

Two canonical presets run on `split_patient_free` ([splits/code_v2/README.md](splits/code_v2/README.md)):
- Cyclic IPW (`configs/train/code100_lynx_v3_cyclic_ipw.json`): 14 epochs using every positive exam plus 266,102 negatives per epoch from a shuffled ring buffer, reweighted by inverse inclusion probability so gradients stay unbiased at natural prevalence.
- Natural (`configs/train/code100_lynx_v3_natural.json`): 10 epochs visiting every training exam once per epoch.

Per-class thresholds are tuned on the validation split after each epoch and stored in `best_f1_val.pt`.

| Model (5 seeds, `split_patient_free`, val thresholds, sample SD) | CODE-Test F1 | CODE-Test PR-AUC | CODE test split F1 | PTB-XL F1 |
|---|---:|---:|---:|---:|
| LYNX v3 + cyclic IPW (`configs/train/code100_lynx_v3_cyclic_ipw.json`) | .890 (.005) | .965 (.003) | .7487 (.0011) | .7880 (.0020) |
| LYNX v3 + natural (`configs/train/code100_lynx_v3_natural.json`) | .886 (.011) | .966 (.003) | .7484 (.0011) | .7862 (.0043) |
| LYNX v2 (`archive/lynx-v2`) | .873 (.012) | - | .7448 (.0010) | .7826 (.0026) |
| LYNX v1 (`archive/lynx-v1`) | .857 (.006) | - | .7404 (.0018) | .7678 (.0033) |

## Datasets

Point `ECG_DATASETS_ROOT` to the directory holding the raw ECG datasets:

```bash
export ECG_DATASETS_ROOT=/path/to/ecg_datasets
```

| Dataset | Split / role | Exams | Access | Source | Path under `$ECG_DATASETS_ROOT` |
|---|---|---:|---|---|---|
| CODE (CODE100) | Train / val / internal test | 2,322,465 annotated (2,316,219 in compact-v2) | Restricted | [SciLifeLab 10.17044/scilifelab.15169716](https://doi.org/10.17044/scilifelab.15169716) | `code100/` (`annotations.csv` + `S<XXX>0000/` WFDB) |
| CODE-Test | Held-out test | 827 | Open | [Zenodo 10.5281/zenodo.3625006](https://doi.org/10.5281/zenodo.3625006) | `code15/codetest_raw.hdf5` |
| PTB-XL 1.0.3 | External test (`code6_strict`) | 21,799 | Open | [PhysioNet 10.13026/kfzx-aw45](https://doi.org/10.13026/kfzx-aw45) | `ptbxl/physionet.org/files/ptb-xl/1.0.3/` |

Pack CODE-Test after downloading the Zenodo release:

```bash
uv run python scripts/dataset/pack_codetest.py \
    --release-dir /path/to/codetest/data \
    --output "$ECG_DATASETS_ROOT/code15/codetest_raw.hdf5"
```

## Installation and quick check

Install [uv](https://docs.astral.sh/uv/) (Python 3.12 required; Linux x86_64 pins PyTorch 2.11 + CUDA 13.0 and matching PyG wheels):

```bash
uv sync --python 3.12
```

Build a 200-exam PTB-XL smoke dataset and train LYNX v3 for two epochs on CPU:

```bash
H5=graph_datasets/ptbxl/ptbxl__vw_pip__k20-p3-l2__500hz__code6strict__bp0p5-40hz-o4__resample-300hz__norm-p95med__natural__compactv2-q256-pr0p5__leads-0-1-2-3-4-5-6-7-8-9-10-11__limit-200.h5
uv run dataset --config configs/dataset/smoke/ptbxl_vw_pip_smoke_200.json
uv run python scripts/dataset/write_patient_hash_split.py --dataset "$H5" \
    --val-fraction 0.2 --seed 9 --output splits/ptbxl_smoke.csv
uv run train --config configs/train/smoke/ptbxl_lynx_v3_smoke.json --device cpu
```

Run tests and checks:

```bash
uv run pytest
uv run ruff check .
uv run ruff format --check .
uv run ty check
uv run pytest -m smoke
```

CUDA kernel tests run with `GPU_INDEX=0 uv run pytest -m gpu`.

## Full training, evaluation, and explainability

Build the compact-v2 datasets:

```bash
uv run dataset --config configs/dataset/vw_pip/code100_vw_pip_k20_p3_l2_compact_v2_bp05_40_norm.json
uv run dataset --config configs/dataset/vw_pip/codetest_vw_pip_k20_p3_l2_compact_v2_bp05_40_norm.json
uv run dataset --config configs/dataset/vw_pip/ptbxl_vw_pip_k20_p3_l2_compact_v2_bp05_40_norm_code6strict.json
```

Train, evaluate, and run v3 explainability:

```bash
CODE100=graph_datasets/code100/code100__vw_pip__k20-p3-l2__wfdb__bp0p5-40hz-o4__resample-300hz__norm-p95med__natural__compactv2-q256-pr0p5__leads-0-1-2-3-4-5-6-7-8-9-10-11.h5
CODETEST=graph_datasets/codetest/codetest__vw_pip__k20-p3-l2__raw_400hz__bp0p5-40hz-o4__resample-300hz__norm-p95med__natural__compactv2-q256-pr0p5__leads-0-1-2-3-4-5-6-7-8-9-10-11.h5
RUN=results/code100_lynx_v3_cyclic_ipw_split_patient_free_s0

uv run train --config configs/train/code100_lynx_v3_cyclic_ipw.json
uv run evaluate --ckpt "$RUN/best_f1_val.pt" --dataset "$CODE100" --test-part --output "$RUN/test_part.json"
uv run evaluate --ckpt "$RUN/best_f1_val.pt" --dataset "$CODETEST" --output "$RUN/codetest.json"
bash scripts/evaluation/eval_ptbxl_code6.sh "$RUN/best_f1_val.pt"
uv run python scripts/explain/explain_v3.py --ckpt "$RUN/best_f1_val.pt" --dataset "$CODETEST" --positives-only --limit 20 --output "$RUN/explain_v3.json"
```

## Repository layout

| Path | Contents |
|---|---|
| `src/dataset/` | Filtering, 3D VCG R-peaks, VW-PIP reduction, exact-integer Dual-NVG, compact-v2 writer, and QA |
| `src/models/` | `LynxECGModel`, `BeatGraphGPS` (Triton kernels), `RegionalReadout`, `BeatLeadTransformer`, and `ClassQueryPool` |
| `src/training/` | Compact-v2 loader, packed batches, splits, cyclic IPW sampling, training loop, evaluation, and metrics |
| `src/explain/` | Integrated Gradients, time-vs-amplitude IG, Dual-NVG occlusion, exact regional and 12-lead Shapley, counterfactuals, and attention |
| `src/config/`, `src/cli/` | Pydantic config schemas and console commands (`dataset`, `dataset-qa`, `train`, `evaluate`) |
| `src/ecg_artifact_io/`, `src/ecg_checkpoint_io/`, `src/ecg_paired_predictions/` | Artifact, checkpoint, and paired-prediction I/O |
| `configs/dataset/`, `configs/train/` | Dataset configs, training presets, and smoke configs |
| `scripts/` | Dataset packing, comparison, evaluation, explainability, and benchmarks ([scripts/README.md](scripts/README.md)) |
| `tests/` | Unit, integration, `smoke`, and `gpu` suites |
| `assets/` | Architecture and pipeline diagrams |

## Citation

Preprint: [https://arxiv.org/abs/2610.41795](https://arxiv.org/abs/2610.41795)

```bibtex
@misc{xavier2026lynxecg,
  title         = {Accurate and Auditable ECG Classification via Visibility Graph Neural Networks},
  author        = {Xavier, Artur and Evangelista, Guilherme Henrique Gomes and Khan, Aitazaz and Ribeiro, Antonio Luiz Pinho and Zaki, Mohammed J. and Parthasarathy, Srinivasan and Meira Jr., Wagner},
  year          = {2026},
  eprint        = {2610.41795},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2610.41795}
}
```

## License

MIT License ([LICENSE](LICENSE)). ECG datasets keep their own licenses and access terms.
