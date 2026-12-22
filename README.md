# LYNX-ECG

LYNX-ECG classifies 12-lead ECGs into six arrhythmias: 1dAVb, RBBB, LBBB, SB, AF and ST. It turns each heartbeat into a small graph, reads the graphs beat by beat and lead by lead, and has tools that test which parts of the ECG each prediction depends on.

![LYNX-ECG overview: a 12-lead ECG becomes one graph per beat, with chain or visibility edges. Three stages read beats, leads and the exam, and give six arrhythmia logits. Below, three kinds of audit: beat regions, leads and timing.](assets/lynx_overview.svg)

This repository has the code to build the datasets, train, evaluate and explain. It has no ECG data and no trained weights.

## Versions

The `main` branch has the current model. The older versions stay on their own branches:

| Version | Branch | Beat graph | Model | Parameters |
|---|---|---|---|---:|
| Current | `main` | At most 20 key points per beat, chain or visibility edges | Graph and attention beat encoder, Beat and Lead Transformers, class queries | 1,250,091 |
| LYNX v2 | [`archive/lynx-v2`](https://github.com/aaaxn/LYNX-ECG/tree/archive/lynx-v2) | Turning points, visibility edges | GINE beat encoder, Beat and Lead Transformers, class queries | 777,775 |
| LYNX v1 | [`archive/lynx-v1`](https://github.com/aaaxn/LYNX-ECG/tree/archive/lynx-v1) | Turning points, visibility edges | GINE beat encoder, GATv2 beat-sequence encoder | 327,371 |

The preprint [*Accurate and Auditable ECG Classification via Visibility Graph Neural Networks*](https://arxiv.org/abs/2610.41795) describes LYNX v1. Use `archive/lynx-v1` to reproduce it.

## Pipeline

### 1. From 12-lead ECG to beat graphs

![Dataset pipeline: filter and normalize the 12 leads, align beats by R peak, keep at most 20 key points per beat, and store only their coordinates. CODE100 takes 15.6 GB, against 102.0 GB for the raw WFDB records, 121.7 GB for uniform points, 164.6 GB for turning points and 1,175.6 GB for all points. Chain or visibility edges are built on load.](assets/lynx_dataset_pipeline.svg)

1. **Preprocess.** A fourth-order zero-phase Butterworth filter keeps 0.5 to 40 Hz. The signal is resampled to 300 Hz and divided by the median across leads of the 95th-percentile amplitude.
2. **Align beats.** R peaks come from one 3D vectorcardiogram (Kors projection of I, II and V1 to V6), so all 12 leads share the same beats. Each beat ends halfway between two R peaks.
3. **Select points.** Visvalingam-Whyatt (L2) and three PIP refinement steps keep at most 20 points per beat. The two ends, R, P, T, the minimum and the maximum always stay.
4. **Store nodes.** The HDF5 file holds the time and amplitude of each point and the span of each beat, and no edges.

The data loader builds the edges of each batch, so all presets read the same file:

- **Chain** (default) links each node to the next one.
- **Visibility** links two nodes when all nodes between them lie below the line that joins them (upper graph) or above it (lower graph). The tests use exact integer arithmetic.

`scripts/dataset/build_ablation_datasets.py` builds the turning-point, uniform and all-point files of the storage comparison.

### 2. Model architecture

![Model architecture: phase 1 runs a three-layer BeatGraphEncoder and a regional readout, phase 2 a two-layer Beat Transformer, attention pooling and the global rhythm, and phase 3 a one-layer Lead Transformer and ClassQueryPool, which gives six logits. The beat timing input is only for handcrafted rhythm.](assets/lynx_model_architecture.svg)

1. **Beat.** Each node has six inputs: amplitude, position in the beat, time from the R peak, the slopes to both neighbors, and the spacing. Each of the three `BeatGraphEncoder` layers adds GINE message passing over the edges and self-attention inside the beat. The attention uses continuous-time RoPE and a bias from the time gap, amplitude gap, slope and edge type of each node pair. `RegionalReadout` pools four windows around the R peak (Early PR, Normal PR, QRS, ST-T), an attention pool and a max pool into one vector per beat.
2. **Lead.** A two-layer Beat Transformer reads the beats of each lead, and an attention pool gives one token per lead. A rhythm vector of the exam is then added to the lead tokens.
3. **Exam.** A one-layer Lead Transformer mixes the 12 leads. `ClassQueryPool` has one learned query per class, followed by a shared MLP and one linear head per class.

The training preset picks the edges and the rhythm input:

| Preset | `adjacency` | `edge_attributes` | `rhythm` | Parameters |
|---|---|---|---|---:|
| `configs/train/code100_chain.json` (default) | `temporal_chain` | `zero` | `learned` | 1,250,091 |
| `configs/train/code100_visibility.json` | `dual_visibility` | `derived` | `handcrafted` | 1,211,243 |
| `configs/train/code100_visibility_cyclic_ipw.json` | `dual_visibility` | `derived` | `handcrafted` | 1,211,243 |

With `learned` rhythm, `IntervalEncoder` makes the rhythm vector from the intervals between beats. With `handcrafted` rhythm, the vector comes from 8 statistics of the exam, and each beat also gets 11 timing features, such as RR intervals and local heart rate.

`model.beat_encoder.type` selects the parts of the beat encoder: `graph_attention` (default), `graph`, `attention` or `pointwise`.

### 3. Training and results

All presets train on `split_patient_free` ([splits/code_v2/README.md](splits/code_v2/README.md)). The chain and visibility presets run 10 epochs and visit every training exam once per epoch. The cyclic IPW preset runs 14 epochs. Each of its epochs uses every positive exam and the next 266,102 negative exams of a shuffled list, and weights the loss to keep the natural class balance.

After each epoch, every class gets the threshold with the best F1 on the validation split. `best_f1_val.pt` stores the thresholds with the weights.

| Model | CODE-Test F1 | CODE-Test PR-AUC | CODE test split F1 | PTB-XL F1 |
|---|---:|---:|---:|---:|
| Chain (`code100_chain.json`) | .895 (.009) | .965 (.001) | .7497 (.0010) | .7903 (.0008) |
| Visibility, cyclic IPW (`code100_visibility_cyclic_ipw.json`) | .890 (.005) | .965 (.003) | .7487 (.0011) | .7880 (.0020) |
| Visibility (`code100_visibility.json`) | .886 (.011) | .966 (.003) | .7484 (.0011) | .7862 (.0043) |
| LYNX v2 | .873 (.012) | - | .7448 (.0010) | .7826 (.0026) |
| LYNX v1 | .857 (.006) | - | .7404 (.0018) | .7678 (.0033) |

Values are the mean and sample SD of macro scores over five seeds, with the validation thresholds. The preprint reports .889 for LYNX v1 on CODE-Test with other settings: another split, a fixed threshold of 0.5 and three seeds.

The chain and visibility presets differ in edges and in rhythm input. When only the edges change, we found no clear difference in macro F1 over five seeds: .887 with chain edges and .886 with visibility edges on CODE-Test.

## Installation

Install [uv](https://docs.astral.sh/uv/) (Python 3.12 required; Linux x86_64 pins PyTorch 2.11 + CUDA 13.0):

```bash
uv sync --python 3.12
```

Run every command on this page from the root of the repository.

## Datasets

Point `ECG_DATASETS_ROOT` to the directory holding the raw ECG datasets:

```bash
export ECG_DATASETS_ROOT=/path/to/ecg_datasets
```

| Dataset | Split / role | Exams | Access | Source | Path under `$ECG_DATASETS_ROOT` |
|---|---|---:|---|---|---|
| CODE (CODE100) | Train / val / internal test | 2,322,465 annotated (2,316,219 in the graph HDF5) | Restricted | [SciLifeLab 10.17044/scilifelab.15169716](https://doi.org/10.17044/scilifelab.15169716) | `code100/` (`annotations.csv` + `S<XXX>0000/` WFDB) |
| CODE-Test | Held-out test | 827 | Open | [Zenodo 10.5281/zenodo.3625006](https://doi.org/10.5281/zenodo.3625006) | `code15/codetest_raw.hdf5` |
| PTB-XL 1.0.3 | External test (`code6_strict`) | 21,799 | Open | [PhysioNet 10.13026/kfzx-aw45](https://doi.org/10.13026/kfzx-aw45) | `ptbxl/physionet.org/files/ptb-xl/1.0.3/` |

Pack CODE-Test after downloading the Zenodo release:

```bash
uv run python scripts/dataset/pack_codetest.py \
    --release-dir /path/to/codetest/data \
    --output "$ECG_DATASETS_ROOT/code15/codetest_raw.hdf5"
```

## Quick check

With PTB-XL downloaded, build a graph HDF5 of 200 exams and train the chain model on it for two epochs on the CPU. The checkpoint goes to `results/ptbxl_smoke_split_patient_free_s55/best_f1_val.pt`.

```bash
H5=graph_datasets/ptbxl/ptbxl__vw_pip__k20-p3-l2__500hz__code6strict__bp0p5-40hz-o4__resample-300hz__norm-p95med__natural__compactv2-q256-pr0p5__leads-0-1-2-3-4-5-6-7-8-9-10-11__limit-200.h5
uv run dataset --config configs/dataset/ptbxl_smoke.json
uv run python scripts/dataset/write_patient_hash_split.py --dataset "$H5" \
    --val-fraction 0.2 --seed 9 --output splits/ptbxl_smoke.csv
uv run train --config configs/train/ptbxl_smoke.json --device cpu
```

Build CODE-Test, then score the small model on it and explain three exams:

```bash
CODETEST=graph_datasets/codetest/codetest__vw_pip__k20-p3-l2__raw_400hz__bp0p5-40hz-o4__resample-300hz__norm-p95med__natural__compactv2-q256-pr0p5__leads-0-1-2-3-4-5-6-7-8-9-10-11.h5
CKPT=results/ptbxl_smoke_split_patient_free_s55/best_f1_val.pt
uv run dataset --config configs/dataset/codetest.json --jobs 4
uv run evaluate --ckpt "$CKPT" --dataset "$CODETEST" --device cpu --output results/smoke_codetest.json
uv run python scripts/explain/explain_model.py --ckpt "$CKPT" --dataset "$CODETEST" --device cpu \
    --limit 3 --analyses attention,region_shapley,lead_shapley --output results/smoke_explain.json
```

`evaluate` refuses exams that the checkpoint was trained or validated on. The same functions work from Python:

```python
from pathlib import Path

import torch

from lynx_ecg.evaluation.predict import open_checkpoint, predict
from lynx_ecg.training.dataset import exam_loader

device = torch.device("cpu")
checkpoint_path = Path("results/ptbxl_smoke_split_patient_free_s55/best_f1_val.pt")
dataset_path = next(Path("graph_datasets/codetest").glob("*.h5"))
checkpoint, model, exams = open_checkpoint(checkpoint_path, dataset_path, device)
loader = exam_loader(exams, device, batch_size=128, num_workers=0)
probabilities = predict(model, loader, device, "predict").probs  # one row per exam
diagnoses = probabilities >= checkpoint.thresholds  # columns follow exams.file.class_names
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

## Full training and evaluation

Build the three datasets. The configs use 32 or 64 processes, and `--jobs` changes that:

```bash
uv run dataset --config configs/dataset/code100.json
uv run dataset --config configs/dataset/codetest.json
uv run dataset --config configs/dataset/ptbxl.json
```

Train and evaluate. The last command writes to `reports/ptbxl_code6_eval/`:

```bash
CODE100=graph_datasets/code100/code100__vw_pip__k20-p3-l2__wfdb__bp0p5-40hz-o4__resample-300hz__norm-p95med__natural__compactv2-q256-pr0p5__leads-0-1-2-3-4-5-6-7-8-9-10-11.h5
CODETEST=graph_datasets/codetest/codetest__vw_pip__k20-p3-l2__raw_400hz__bp0p5-40hz-o4__resample-300hz__norm-p95med__natural__compactv2-q256-pr0p5__leads-0-1-2-3-4-5-6-7-8-9-10-11.h5
RUN=results/code100_chain_split_patient_free_s0

uv run train --config configs/train/code100_chain.json
uv run evaluate --ckpt "$RUN/best_f1_val.pt" --dataset "$CODE100" --test-part --output "$RUN/test_part.json"
uv run evaluate --ckpt "$RUN/best_f1_val.pt" --dataset "$CODETEST" --output "$RUN/codetest.json"
bash scripts/evaluation/eval_ptbxl_code6.sh "$RUN/best_f1_val.pt"
```

## Repository layout

| Path | Contents |
|---|---|
| `src/lynx_ecg/data/` | Filtering, 3D VCG R-peaks, node reduction, visibility graphs, HDF5 build, and dataset checks |
| `src/lynx_ecg/model/` | `LynxECGModel`, its beat, lead, and exam stages, and the Triton kernels |
| `src/lynx_ecg/training/` | HDF5 loader, splits, sampling, checkpoints, and the training loop |
| `src/lynx_ecg/evaluation/` | Prediction, metrics, model comparison, and efficiency |
| `src/lynx_ecg/explain/` | Attributions, interventions, and clinical checks behind `explain_model.py` |
| `src/lynx_ecg/config/`, `src/lynx_ecg/cli/` | Config schemas and the commands `dataset`, `dataset-qa`, `train`, and `evaluate` |
| `configs/dataset/`, `configs/train/` | Dataset configs, training presets, and smoke configs |
| `scripts/` | Dataset packing, evaluation, and explanation ([scripts/README.md](scripts/README.md)) |
| `tests/` | Unit, integration, `smoke`, and `gpu` suites |
| `assets/` | Architecture and pipeline diagrams |

## Citation

If you use this code, please cite the preprint:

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
