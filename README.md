# Kaggle notebooks

Analyses of public Kaggle datasets. One folder per dataset: a research plan,
`data/` (downloaded from Kaggle, not committed) and analysis notebooks.

| Notebook | Kaggle dataset | Kaggle notebook |
|----------|----------------|-----------------|
| [credit_score/01_baseline_eda_and_calibration.py](credit_score/01_baseline_eda_and_calibration.py) | [Credit score classification](https://www.kaggle.com/datasets/parisrohan/credit-score-classification) | not published yet |

## Setup

Requires [uv](https://docs.astral.sh/uv/). From the repo root:

```sh
uv sync
```

This creates `.venv/` with the pinned Python and all dependencies from
`pyproject.toml`. Prefix commands with `uv run` to use it:

```sh
uv run jupyter lab
```

## Jupytext

`.ipynb` files are not committed. Every notebook is stored as a percent-format
Python script (`# %%` cell markers) paired with its `.ipynb` through
[jupytext](https://jupytext.readthedocs.io/) (see `jupytext.toml`); the `.py`
file is the source of truth.

After cloning, recreate the `.ipynb` files:

```sh
uv run jupytext --sync credit_score/*.py
```

then run them top to bottom to fill in outputs:

```sh
uv run jupyter nbconvert --execute --inplace credit_score/01_baseline_eda_and_calibration.ipynb
```

In Jupyter Lab you can also right-click a `.py` script > Open With > Notebook;
saving keeps both files in sync. New notebooks need no extra steps:
`jupytext.toml` pairs every notebook in the repo automatically.

Notebooks read `FAST` from the environment: `FAST=1` runs a sub-minute smoke
pass on a subsample, useful to check a notebook end to end before a full run:

```sh
cd credit_score && FAST=1 uv run python 01_baseline_eda_and_calibration.py
```

## Data

Download each dataset into that folder's `data/` directory (public datasets
need no Kaggle credentials):

```sh
uv run kaggle datasets download -d parisrohan/credit-score-classification -p credit_score/data --unzip
```
