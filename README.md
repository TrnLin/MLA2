# Fashion Intelligence

[![Python](https://img.shields.io/badge/Python-3.12-3776ab.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.13-ee4c2c.svg)](https://pytorch.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-f7931e.svg)](https://scikit-learn.org/)
[![Validation](https://img.shields.io/badge/Validation-5--Fold%20CV%20%2B%20Sealed%20Holdout-0d9488.svg)](#data-split--evaluation-protocol)

A collaborative computer vision system for **multi-attribute fashion classification** (`article_type`, `season`, `gender`, `usage`) and **Top-K visual similarity search**. Built around a single leakage-free 5-fold cross-validation split, sealed holdout evaluation, and from-scratch PyTorch architectures benchmarked against classical and pretrained baselines.

[Architecture](#architecture) · [Tasks & Notebooks](#tasks--notebooks) · [Quick Start](#quick-start) · [Data & Split Protocol](#data-split--evaluation-protocol) · [Repository Structure](#repository-structure)

---

## Architecture

```mermaid
flowchart LR
    Raw["Fashion Product Images\n(38,612 Indexed Samples)"]
    Prep["Shared Data Preparation\n(Byte Hashing + Quarantine + Splits)"]
    Dev["Development Set\n32,773 Samples (5-Fold CV)"]
    Holdout["Sealed Holdout\n5,778 Samples (Final Eval Only)"]
    T1["Task 1: Article Type\nMulti-Class Classification"]
    T2["Task 2: Season\nMulti-Task CNN & Calibration"]
    T3["Task 3: Gender & Usage\nAttribute Classification"]
    T4["Task 4: Visual Search\nHigh-Res Top-K Retrieval"]

    Raw --> Prep
    Prep --> Dev
    Prep --> Holdout
    Dev --> T1 & T2 & T3 & T4
    T1 & T2 & T3 & T4 -. "Frozen Final Eval" .-> Holdout
```

---

## Tasks & Notebooks

All workflows are organized in numbered order so exploratory analysis, model benchmarks, and final holdout evaluations can be reproduced step by step:

| Stage | Notebook | Scope |
| :--- | :--- | :--- |
| **Foundation** | [`00_problem_definition.ipynb`](notebooks/00_problem_definition.ipynb) | Problem framing, target definitions, users, and success criteria |
| **Foundation** | [`01_data_preparation.ipynb`](notebooks/01_data_preparation.ipynb) | Integrity checks, image byte hashing, canonical splits, and EDA (Tasks 1–3) |
| **Task 1** | [`02_task1_part1_article_type.ipynb`](notebooks/02_task1_part1_article_type.ipynb) | Article-type model comparisons and architecture selection |
| **Task 1** | [`03_task1_part2_final_evaluation.ipynb`](notebooks/03_task1_part2_final_evaluation.ipynb) | Article-type final model evaluation and test predictions |
| **Task 2** | [`04_task2_part1_season.ipynb`](notebooks/04_task2_part1_season.ipynb) | Season classification benchmarks (classical SVM to multi-task CNNs) |
| **Task 2** | [`05_task2_part2_final_evaluation.ipynb`](notebooks/05_task2_part2_final_evaluation.ipynb) | Season final sealed-holdout results, calibration, and error analysis |
| **Task 3** | [`06_task3_part1_gender_usage.ipynb`](notebooks/06_task3_part1_gender_usage.ipynb) | Gender and usage model comparisons and selection |
| **Task 3** | [`07_task3_part2_final_evaluation.ipynb`](notebooks/07_task3_part2_final_evaluation.ipynb) | Gender and usage final evaluation and error analysis |
| **Task 4** | [`08_task4_part1_image_eda.ipynb`](notebooks/task-4/08_task4_part1_image_eda.ipynb) | High-resolution catalog audit and split alignment |
| **Task 4** | [`09_task4_part2_visual_search.ipynb`](notebooks/task-4/09_task4_part2_visual_search.ipynb) | Visual retrieval methods, embedding comparisons, and selection |
| **Task 4** | [`10_task4_part3_final_evaluation.ipynb`](notebooks/task-4/10_task4_part3_final_evaluation.ipynb) | Visual search final evaluation, latency, and failure cases |
| **Task 4** | [`11_task4_part4_search_demo.ipynb`](notebooks/task-4/11_task4_part4_search_demo.ipynb) | Interactive Top-K visual search demo on development or custom images |

---

## Quick Start

### Prerequisites

- **Python 3.12** (locked dependency baseline)
- Optional: NVIDIA GPU with CUDA 12.6 support (CPU wheels are also supported)

### 1. Create Environment & Install

Recommended cross-platform setup with `uv`:

```bash
uv venv --python 3.12 --seed .venv
uv pip install --python .venv --torch-backend cu126 \
  -c requirements/constraints-py312.txt -e ".[app,dev]"
```

For CPU-only machines:

```bash
uv pip install --python .venv --torch-backend cpu \
  -c requirements/constraints-py312.txt -e ".[app,dev]"
```

<details>
<summary><b>Alternative setup with standard <code>venv</code> / <code>pip</code> (Linux, macOS, Windows)</b></summary>

Linux / macOS:

```bash
python3.12 -m venv .venv
./.venv/bin/python -m pip install \
  --extra-index-url https://download.pytorch.org/whl/cu126 \
  -c requirements/constraints-py312.txt -e ".[app,dev]"
```

Windows PowerShell:

```powershell
.\.venv\Scripts\python.exe -m pip install `
  --extra-index-url https://download.pytorch.org/whl/cu126 `
  -c requirements\constraints-py312.txt -e ".[app,dev]"
```

</details>

### 2. Verify Installation & Run Checks

```bash
uv pip check --python .venv
uv run --python .venv python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
uv run --python .venv pytest
```

If using a non-editable wheel install, point the package at your checkout root:

```bash
export FASHION_PROJECT_ROOT="/absolute/path/to/MLA2"
```

---

## Data Split & Evaluation Protocol

### Canonical Split (`data/processed/splits.csv`)

Every classification and retrieval task shares a single split to prevent cross-task or near-duplicate leakage:

| Partition | Samples | Usage |
| :--- | :---: | :--- |
| `development` | 32,773 | Assigned `cv_fold` in `{0..4}` for training, tuning, and model selection |
| `holdout` | 5,778 | Sealed internal test set opened once per task after freezing all model choices |
| `quarantine` | 61 | Excluded corrupted or invalid records |

All preprocessing and learned statistics are fit strictly on each fold's training split via `fashion.data.dataset.get_cv_split` or `iter_cv_folds`.

### Shared Data Preparation (Tasks 1–3)

Place the base dataset files under `data/raw/teacher/` (see `data/raw/README.md`), then run [`01_data_preparation.ipynb`](notebooks/01_data_preparation.ipynb) in a fresh kernel. Normal execution validates the cached artifacts; to rebuild from raw files in an isolated child process:

```bash
FASHION_DATA_PREPARATION_MODE=full ./.venv/bin/python -m jupyter lab
```

### High-Resolution Catalog (Task 4 Visual Search)

1. Download version 1 of the [Fashion Product Images Dataset](https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-dataset/data).
2. Extract only `images.csv` and `images/` (44,441 JPEGs, ~14 GB, gitignored) into:

```text
data/raw/external/fashion_product_images_v1/
├── images.csv
└── images/
```

3. Verify integrity from the repository root:

```bash
test -f data/raw/external/fashion_product_images_v1/images.csv
test "$(find data/raw/external/fashion_product_images_v1/images \
  -maxdepth 1 -type f -name '*.jpg' | wc -l)" -eq 44441
printf '%s  %s\n' \
  '64dfd2449f22e39120e2ab4b0230a4521f27a3b3513e5eee5cc000ad865df831' \
  'data/raw/external/fashion_product_images_v1/images.csv' | sha256sum --check
```

Then run [`08_task4_part1_image_eda.ipynb`](notebooks/task-4/08_task4_part1_image_eda.ipynb) to align high-resolution assets to `data/processed/splits.csv`.

---

## Engineering Principles

- **From-scratch models with honest benchmarks:** Core models are trained from scratch in PyTorch; pretrained backbones serve strictly as comparison baselines.
- **Centralized experiment tracking:** Every run logs metrics and metadata through `fashion.train.registry` into `results/runs.csv`.
- **Single split discipline:** No ad-hoc splits; holdout metrics are recorded only after model selection and hyperparameters are locked.
- **Failure and slice auditing:** Every task pairs headline metrics with error galleries, slice breakdowns, latency profiles, and probability calibration checks.

---

## Repository Structure

```text
.
├── src/fashion/      # Reusable Python package (data, models, training, retrieval, tasks 1–4)
├── notebooks/        # End-to-end EDA, model comparison, final evaluation, and demo notebooks
├── scripts/          # Reproducible CLI training, evaluation, and benchmark runners
├── configs/          # Task and experiment configuration files
├── models/           # Saved model checkpoints and metadata
├── results/          # Logged runs (runs.csv), figures, evidence, and test predictions
├── tests/            # Automated contract, schema, and data-leakage pytest suites
├── docs/             # Architecture decisions and technical notes
└── data/             # Local raw datasets (gitignored) and processed split manifests
```
