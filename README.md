# Learned batched region selection for building change detection

Sultan Kasenov and Ramazan Duisenbek, Nazarbayev University.

BIT detects building changes between aligned aerial images. A learned selector scores a 4x4 grid from a coarse overview, then processes selected 256x256 regions together in one batch. This repository includes the final LEVIR-CD weights, policies, experiment records and [six-page report](overleaf_ieee_template/main.pdf).

Repository: <https://github.com/sula234/DL_project>. Release version: `v1.0` (package `1.0.0`). Tagged source and report: [v1.0 release](https://github.com/sula234/DL_project/releases/tag/v1.0). Run commands from the repository root.

## Setup

Use Python 3.10. Experiments used PyTorch 2.5.1, CUDA 12.1 and an NVIDIA RTX 3060.

```bash
git clone https://github.com/sula234/DL_project.git
cd DL_project
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
python -m pip install -e . --no-deps
```

`requirements.txt` pins runtime dependencies and CUDA wheels; `requirements-dev.txt` adds Ruff. `requirements-lock.txt` records the original experiment environment. For CPU-only use, replace the last two install commands with:

```bash
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e . pytest==8.3.3 ruff==0.8.6
```

BIT is vendored in `third_party/BIT_CD` at commit `adcd7aea6f234586ffffdd4e9959404f96271711` with compatibility fixes. Its current constructor downloads generic ResNet-18 ImageNet weights on first use before restoring the trained detector; allow internet access for the first model load. CPU inference is supported but slower. Use the editable installation above: this package relies on the vendored code and repository-relative config/artifact paths.

## Data

The [official LEVIR-CD dataset](https://justchenhao.github.io/LEVIR/) contains 445 training, 64 validation and 128 test image pairs at 1024x1024. Download and prepare it in one command:

```bash
python scripts/setup_data.py
```

The downloader uses the authors' official Drive IDs. Archives go to `data/archives/{train,val,test}.zip`; prepared crops go to `data/LEVIR_CD/{A,B,label,list}`. Preparation verifies paired filenames, dimensions, split separation and binary masks, and saves archive hashes and a crop provenance manifest. If Drive requires manual access, place the official ZIPs in `data/archives/` and run `python scripts/prepare_data.py`. Raw datasets and caches are ignored by Git.

Two sample images are included in `reports/main/assets/example_before.png` and `example_after.png` for prediction without the dataset. Inputs must be aligned 1024x1024 RGB images; ground truth is not required for prediction. Dataset and upstream code usage terms remain those of their authors.

The WHU-CD Colab workflow contributed by Ramazan is in [notebooks/whu_cd_zoom_colab.ipynb](notebooks/whu_cd_zoom_colab.ipynb). Its plots and reported results are included in the paper; final WHU-CD checkpoints and raw logs are still to be added. The command-line training/evaluation workflow below covers LEVIR-CD.

## Train in one command

```bash
python scripts/train.py --output runs/reproduce_seed42
```

This trains BIT, builds train/validation coarse/fine caches, trains the utility router, builds predicted feedback, trains the usefulness selector, and calibrates sequential and batched policies on validation data only. Generated configs, checkpoints, CSV histories and per-stage logs go into a new directory; existing outputs are refused. Full training can take hours and needs disk space for caches.

```bash
# Inspect configs and stage order without running training:
python scripts/train.py --output runs/reproduce_seed42 --dry-run
# Train only BIT:
python scripts/train.py --stage detector --output runs/new_detector
# Retrain selectors from the released detector:
python scripts/train.py --stage selectors --detector-checkpoint artifacts/models/bit_best.pt --output runs/new_selectors
```

The fixed seed is **42**. Training seeds Python, NumPy, PyTorch, CUDA and data-loader workers, disables cuDNN benchmarking and enables deterministic cuDNN behavior. Checkpoints record configuration and training state. Identical seeds do not guarantee identical numerics or timing across different hardware/software. Model selection and calibration use validation data; test data is held out.

## Evaluate in one command

```bash
python scripts/evaluate.py --output results/local/evaluation
```

This evaluates all 128 test scenes using the released all-tile reference and batched selector. Outputs are `metrics.json`, `metrics.csv` and `evaluation.log`, with pooled precision, recall, F1, IoU, per-scene timings and checkpoint fingerprints. Timing uses three warmups, rotated order and CUDA synchronization, excluding ZIP reads, loading and scoring. Use `--device cpu` for CPU execution; `--limit 2` produces an explicitly marked debug run.

For a newly trained workflow:

```bash
python scripts/evaluate.py --config runs/reproduce_seed42/configs/stopping.json --policy runs/reproduce_seed42/batched/policy.json --output results/local/reproduced
```

Detector-only evaluation: `python -m cd_project.evaluate --checkpoint artifacts/models/bit_best.pt --output results/local/detector.json`.

## Predict using the included weights

```bash
python -m cd_project.zoom_batch_predict --before reports/main/assets/example_before.png --after reports/main/assets/example_after.png --output results/local/prediction
```

Outputs: `mask.png`, `selected_regions.jpg`, `prediction.json`. The frozen threshold is 0.25; `--threshold 0` selects all sixteen regions.

## Final artifacts and results

| LEVIR-CD method | F1 (%) | IoU (%) | Mean latency (ms) |
| --- | ---: | ---: | ---: |
| All 16 tiles, one batch | 88.44 | 79.28 | 106.61 |
| Learned batched selection | 88.19 | 78.87 | 92.99 |

The selector uses 8.16 tiles on average across 128 test scenes. These are single-seed results on the recorded RTX 3060 environment. Accuracy and latency come from separate frozen runs, as in the paper; [results/README.md](results/README.md) identifies the sources.

- Detector: `artifacts/models/bit_best.pt`, epoch 28, approximately 61 MiB.
- Final selector: `runs/zoom_stopping/best_router.pt`, epoch 61, also in `artifacts/models/zoom_selector.pt`.
- Frozen batched policy: `runs/zoom_batch_stopping/policy.json`.
- Metrics table, plots, training histories, stdout and checkpoint hashes: [`results/`](results/).
- Final report PDF and LaTeX: [`overleaf_ieee_template/`](overleaf_ieee_template/).

Checkpoints are included in Git. Preserve policy/checkpoint paths: loaders verify their SHA-256 relationships. Raw datasets, caches and intermediate snapshots are excluded.

## Structure and checks

```text
src/cd_project/         datasets, BIT wrapper, training, selectors, inference
configs/               experiment configurations, seed 42
notebooks/             exploration of saved results
scripts/               download, preparation, training, evaluation, packaging
tests/                 metrics, geometry, alignment and selection tests
results/               frozen metrics, plots, logs, artifact manifest
artifacts/models/      final detector and selector
third_party/BIT_CD/    pinned upstream implementation
overleaf_ieee_template/ report source and PDF
```

```bash
python -m ruff check src scripts tests
python -m ruff format --check src scripts tests
python -m pytest -q
```

Format with `python -m ruff format src scripts tests`. GitHub Actions runs these checks on CPU. Unit tests use synthetic inputs and require no data/model downloads. The optional notebook can be opened in Jupyter; it is not needed to train or evaluate.

Rebuild exports with `python scripts/export_results.py`. Compile the report with `latexmk -pdf main.tex` inside `overleaf_ieee_template/`; on Overleaf select pdfLaTeX and `main.tex`.
