# Everbloom

Machine learning from scratch, one algorithm at a time.

Everbloom is a hands-on learning repository for implementing ML algorithms
with NumPy, then rebuilding them in Keras and PyTorch. Each topic connects
the mathematics to code, experiments, and practical projects.

![Python](https://img.shields.io/badge/Python-3.12-blue)
![NumPy](https://img.shields.io/badge/NumPy-Latest-013243?logo=numpy&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-Latest-D00000?logo=keras&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Latest-red)
![License](https://img.shields.io/badge/License-MIT-yellow)

## What's inside

- **Implementations** — NumPy-first models and framework versions.
- **Notebooks** — Math walkthroughs, visualizations, and comparisons.
- **Experiments** — Reproducible runs using original paper datasets when feasible.
- **Projects** — One or more applications per algorithm.
- **Articles** — Shareable write-ups on the methods and results.


## Explore

- **Learning site** — Interactive notebooks, experiments, and articles.
- **Implementations** — Models organized by algorithm and framework.
- **Projects** — Practical applications and paper reproductions.
- **Roadmap** — [Learning sequence and progress](ROADMAP.md).

## Getting started

Install [uv](https://docs.astral.sh/uv/) and [Quarto](https://quarto.org/docs/get-started/), then:

```bash
uv sync
uv run pytest
quarto preview
```

# Structure
```text
everbloom/
├── README.md
├── ROADMAP.md
├── LICENSE
├── pyproject.toml
├── uv.lock
├── Taskfile.yml
├── .pre-commit-config.yaml
├── .gitignore
├── .python-version
├── _quarto.yml
├── index.qmd
│
├── .github/
│   ├── workflows/
│   │   ├── ci.yml
│   │   └── publish.yml
│   └── ISSUE_TEMPLATE/
│
├── src/
│   └── everbloom/
│       ├── __init__.py
│       ├── common/
│       │   ├── __init__.py
│       │   ├── metrics.py
│       │   ├── preprocessing.py
│       │   └── reproducibility.py
│       ├── supervised/
│       │   ├── __init__.py
│       │   ├── linear_regression/
│       │   │   ├── __init__.py
│       │   │   ├── numpy/
│       │   │   │   ├── __init__.py
│       │   │   │   └── model.py
│       │   │   ├── keras/
│       │   │   │   ├── __init__.py
│       │   │   │   └── model.py
│       │   │   └── pytorch/
│       │   │       ├── __init__.py
│       │   │       └── model.py
│       │   ├── logistic_regression/
│       │   └── decision_tree/
│       ├── unsupervised/
│       │   ├── __init__.py
│       │   ├── kmeans/
│       │   └── pca/
│       └── deep_learning/
│           ├── __init__.py
│           ├── ann/
│           ├── cnn/
│           ├── rnn/
│           ├── lstm/
│           └── transformer/
│
├── notebooks/
│   ├── index.qmd
│   ├── supervised/
│   │   └── linear_regression/
│   │       ├── 01_math.qmd
│   │       ├── 02_numpy.qmd
│   │       └── 03_framework_comparison.qmd
│   ├── unsupervised/
│   └── deep_learning/
│
├── experiments/
│   ├── index.qmd
│   └── supervised/
│       └── linear_regression/
│           ├── README.md
│           ├── configs/
│           │   └── baseline.yaml
│           ├── run.py
│           └── results/
│               └── metrics.csv
│
├── projects/
│   ├── index.qmd
│   └── house_price_prediction/
│       ├── README.md
│       ├── run.py
│       └── report.qmd
│
├── papers/
│   ├── index.qmd
│   └── deep_learning/
│       └── lstm/
│           ├── notes.qmd
│           └── reproduction.md
│
├── articles/
│   ├── index.qmd
│   └── supervised/
│       └── linear-regression-from-scratch.qmd
│
├── data/
│   ├── README.md
│   ├── raw/
│   └── processed/
│
├── tests/
│   ├── unit/
│   │   └── supervised/
│   │       └── linear_regression/
│   │           ├── test_numpy.py
│   │           ├── test_keras.py
│   │           └── test_pytorch.py
│   ├── integration/
│   └── parity/
│       └── test_linear_regression.py
│
├── docs/
│   ├── templates/
│   │   ├── algorithm.qmd
│   │   ├── paper-reproduction.md
│   │   └── project.md
│   └── assets/
│       ├── images/
│       └── styles.css
└── scripts/
    └── download_data.py
```
