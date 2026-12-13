# Runbook: see and reproduce the results

There are four levels. Start at the top and stop when you have what you need.

| Level | What you get | What you need | Time |
|---|---|---|---|
| 1. Read | Every number and figure in the report | A clone of this repo | Minutes |
| 2. Rebuild | Regenerate the report's tables and check every stored number | The datasets | Under a minute, plus reading the test files once |
| 3. Retrain | Rerun one model, or a whole batch of runs | The datasets, and a GPU for the large neural runs | Seconds to hours |
| 4. Extension | The Istella22 + ColBERTv2 experiment | Istella22, a GPU, a Kaggle account | About a day (see `docs/ISTELLA22_COLBERT.md`) |

## Setup

You need Python 3.11 to 3.13 and [uv](https://docs.astral.sh/uv/). On macOS, LightGBM also needs
OpenMP: `brew install libomp`.

```bash
uv sync
```

```bash
uv run pytest -q
```

The tests take about 10 seconds and should all pass.

## Level 1: read the results

No data or training needed.

| File | What it is |
|---|---|
| `docs/report.pdf` | The final report |
| `docs/RESULT_INTUITION.md` | The findings in plain language |
| `results/final/main_table.md` | Our scores next to the paper's, for every dataset and model |
| `results/final/facts.md` | Every number the report uses, with the file it comes from |
| `results/final/provenance.md` | Which machine produced each result |
| `results/istella22_colbert_nested/summary.md` | Results of the ColBERT extension |

`docs/RESULTS.md` explains every folder under `results/`.

Figure 1 is drawn only from files in `results/final/`, so you can redraw it without any data:

```bash
uv run python scripts/report_figures.py
```

## Level 2: rebuild the tables

The repo includes every run's result file and its saved test scores. It does not include the
trained models, because they are too large.

`scripts/analyze.py` recomputes each score from the test labels and checks it against the score
the run saved. If any score differs, it stops with an error. It then rewrites every table in
`results/final/`.

1. Download the datasets and put them in `data/raw/` (see `docs/DATASETS.md`).
2. Run:

   ```bash
   uv run python scripts/analyze.py --skip-latency
   ```

   `--skip-latency` skips the speed test, which needs the trained models.
3. Check the output. `git diff --stat` should show only `results/final/facts.md` changed: the
   four speed rows are removed. Put them back with:

   ```bash
   git checkout results/final/facts.md
   ```

## Level 3: retrain

First, send new results to a separate folder so the committed ones are not overwritten:

```bash
export LTR_RESULTS_DIR=$PWD/results_rerun
```

### One run

These two runs use the report's settings for MQ2008 and reproduce its numbers exactly. Each takes
under a minute on a laptop.

```bash
uv run python scripts/run_lgbm.py MQ2008 --leaves 31 --min-leaf 20 --save-scores --tag _es_l31
```

```bash
uv run python scripts/run_dasalc.py MQ2008 --hidden 512 --layers 3 --attn-layers 4 --heads 2 --head-size 100 --batch 128 --list-size 200 --out-dropout 0.4 --patience 10 --epochs 60 --noise 0 --save-scores --tag _p_h512_noise0
```

Each writes a JSON file to `results_rerun/lgbm/` or `results_rerun/dasalc/`. Compare it with the
file of the same name in `results/`. Add `--help` to either script to see all options.

To check LambdaMART's gradients by hand against LightGBM on one query:

```bash
uv run python scripts/hand_check_lambdas.py
```

### A batch of runs (a suite)

Every result in the report comes from a named suite in `configs/suites.py`. `scripts/run_suite.py`
runs a suite the same way on a laptop, Colab or Kaggle. It skips runs that already have a result
file, so you can stop and restart it.

```bash
uv run python scripts/run_suite.py --help
```

```bash
uv run python scripts/run_suite.py lgbm_small --list
```

```bash
uv run python scripts/run_suite.py lgbm_small --smoke
```

```bash
uv run python scripts/run_suite.py lgbm_small
```

`--help` lists the suite names, `--list` shows a suite's runs, and `--smoke` does a quick test
run into a `_smoke` folder.

Where each result came from, and how long it took:

| Result | Suite | Machine | Time |
|---|---|---|---|
| LambdaMART on WEB30K, Yahoo, WEB10K, Istella-S | `lgbm_grid_web30k`, `lgbm_grid_yahoo`, `lgbm_grid_web10k`, `lgbm_grid_istella_s` | Laptop (CPU) | 3 h, 1 h, 40 min, 50 min |
| LambdaMART on full Istella | `lgbm_istella_l200`, `lgbm_istella_l500`, `lgbm_istella_l1000` | Kaggle (needs about 20 GB RAM) | 2 to 3 h each |
| LambdaMART on MQ2007, MQ2008 | `lgbm_small` | Laptop | Seconds |
| DASALC on WEB30K | `dasalc_web30k`, `dasalc_long_web30k` | Colab GPU | 2 h, 3 to 4 h |
| DASALC on Yahoo, Istella-S | `dasalc_long_yahoo`, `dasalc_long_istella_s` | Colab GPU | About 3 h each |
| DASALC on full Istella | `dasalc_long_istella` | Colab GPU with high RAM | About 3.5 h |
| DASALC on MQ2007, MQ2008, WEB10K | `dasalc_small` | Laptop | 25 min |
| Training-size test | `lgbm_trainfrac_web30k`, `dasalc_trainfrac_web30k` | Laptop, Colab | About 15 min each |
| Full-list test | `dasalc_fulllist_web30k_s0`, `_s1`, `_s2` | Colab GPU | About 45 min each |

The training-size suites reuse the best WEB30K settings, so run the WEB30K suites first.

### On Colab

1. Run `./scripts/make_bundle.sh`. It creates `dist/code.zip` and one data zip per dataset.
2. Upload these zips to a `ltr` folder in your Google Drive.
3. Open the matching notebook from `notebooks/`. Each one says which runtime to choose and how long
   it takes. Choose that runtime and run all cells.
4. Results are saved to `ltr/outputs_<suite>.zip` in your Drive after every run, so a disconnect
   loses only the run in progress.
5. Unzip the outputs into `results/`:

   ```bash
   unzip outputs_<suite>.zip -d results/
   ```

### On Kaggle

Follow `docs/KAGGLE.md`. The job folders are in `kaggle/`. Before you push a job, replace the
username `rohanrajendra12` with your own in its `kernel-metadata.json` and in
`scripts/make_bundle.sh`.

## Troubleshooting

| Problem | Fix |
|---|---|
| LightGBM fails to import on macOS | Run `brew install libomp` |
| `uv` uses the wrong Python version | Put `PYENV_VERSION=<version>` in front of the command, for example `PYENV_VERSION=3.11.15 uv sync` |
| The first run on a dataset shows no output for several minutes | It is reading the raw text files (WEB30K about 5 min, full Istella about 25 min). Later runs load a cache from `data/cache/` in seconds |
| `analyze.py` stops with a score mismatch | The dataset file may differ from ours. Check its MD5 against `docs/DATASETS.md` |
| Full Istella runs out of memory | It needs about 20 GB RAM. Use Kaggle or a high-RAM Colab runtime |
| A Kaggle GPU job waits in the queue for hours | Its `kernel-metadata.json` must set `"machine_shape": "NvidiaTeslaT4"` (see `docs/KAGGLE.md`) |
