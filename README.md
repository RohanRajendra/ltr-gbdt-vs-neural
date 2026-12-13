# GBDT vs. Neural Rankers, and Embeddings as Tree Features

A CS6140 term project (Track 1: replicate and critique). It reproduces the comparison in
Qin et al., *Are Neural Rankers still Outperformed by Gradient Boosted Decision Trees?* (ICLR 2021),
between LambdaMART (tree-based, run with LightGBM) and DASALC (their neural ranker), on seven
learning-to-rank datasets. An extension then tests ColBERTv2 text-matching scores as extra
LambdaMART features on Istella22.

The full write-up is in [`docs/report.pdf`](docs/report.pdf).

## Results

- **LambdaMART matches the paper almost exactly**, which shows the setup is sound.
- **DASALC comes in a little below the paper.** On WEB30K, averaging three DASALC runs ties
  LambdaMART (50.10 vs 50.04 NDCG@5). On every other dataset, LambdaMART wins.
- **DASALC loses most on queries with many documents.** Training it on whole lists instead of
  lists cut to 200 documents halves that gap.
- **DASALC scores about 32 times faster** than the tuned LambdaMART model, and a 50/50 blend of the
  two beats either one alone.
- **Extension:** adding five ColBERTv2 features to Istella22's 220 features raises NDCG@5 from
  72.56 to 73.52.

Test NDCG@5 (×100) on the paper's three datasets:

| Dataset | LambdaMART (ours) | LambdaMART (paper) | DASALC, 3-run average (ours) | DASALC ensemble (ours) | DASALC ensemble (paper) |
|---|---|---|---|---|---|
| MSLR-WEB30K | 50.04 | 49.66 | 48.99 | 50.10 | 51.72 |
| Yahoo Set 1 | 75.24 | 74.21 | 72.47 | 73.33 | 74.07 |
| Istella | 71.16 | 71.24 | 65.14 | 67.01 | 71.32 |

DASALC rows use no noise (σ = 0), its best setting in our runs. All seven datasets:
[`results/final/main_table.md`](results/final/main_table.md). A plain-language summary:
[`docs/RESULT_INTUITION.md`](docs/RESULT_INTUITION.md).

## Quick start

You need Python 3.11 to 3.13 and [uv](https://docs.astral.sh/uv/). On macOS, also run
`brew install libomp` (LightGBM needs it).

```bash
uv sync
```

```bash
uv run pytest -q
```

Redraw the report's Figure 1 from the committed results (no data needed):

```bash
uv run python scripts/report_figures.py
```

To train a model, download MQ2008 (15 MB, see [`docs/DATASETS.md`](docs/DATASETS.md)). Send new
results to a separate folder so the committed ones are not overwritten, then run:

```bash
export LTR_RESULTS_DIR=$PWD/results_rerun
```

```bash
uv run python scripts/run_lgbm.py MQ2008 --leaves 31 --min-leaf 20
```

[`docs/RUNBOOK.md`](docs/RUNBOOK.md) covers everything else, from rebuilding every table to
retraining on Colab and Kaggle.

## Documentation

| Document | What it covers |
|---|---|
| [`docs/RUNBOOK.md`](docs/RUNBOOK.md) | How to read, rebuild and reproduce the results |
| [`docs/DATASETS.md`](docs/DATASETS.md) | Where to get each dataset and how to set it up |
| [`docs/PIPELINE.md`](docs/PIPELINE.md) | How the code fits together, from raw data to the report's tables |
| [`docs/RESULTS.md`](docs/RESULTS.md) | What each folder and file name under `results/` means |
| [`docs/ISTELLA22_COLBERT.md`](docs/ISTELLA22_COLBERT.md) | The ColBERTv2 extension, step by step |
| [`docs/KAGGLE.md`](docs/KAGGLE.md) | Kaggle setup and measured run times |
| [`docs/RESULT_INTUITION.md`](docs/RESULT_INTUITION.md) | The findings in plain language |
| `docs/proposal.pdf`, `docs/checkpoint.pdf`, `docs/report.pdf` | The proposal, checkpoint and final report |

## Repository layout

| Path | What it holds |
|---|---|
| `src/ltr/` | Library code: data loader, NDCG metric, DASALC model |
| `scripts/` | Training, analysis, figure and packaging scripts |
| `configs/suites.py` | Every batch of runs behind the report |
| `notebooks/` | Colab notebooks that ran the GPU suites |
| `kaggle/` | Kaggle job folders |
| `results/` | Every result file and the report's tables (`results/final/`) |
| `tests/` | Tests for the metric and the DASALC model |
| `tex/` | LaTeX source of the proposal, checkpoint and report |
| `docs/` | Documentation and the PDFs |
| `data/` | Datasets (not committed; see [`docs/DATASETS.md`](docs/DATASETS.md)) |

## License

Code: MIT (see [`LICENSE`](LICENSE)). The datasets have their own non-commercial licenses and are
not included.
