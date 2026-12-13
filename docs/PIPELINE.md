# How the pipeline works

This page explains how a raw dataset file becomes a number in the report. For the commands to run,
see `docs/RUNBOOK.md`.

```mermaid
flowchart LR
    A[Raw dataset<br>data/raw/] --> B[Loader<br>src/ltr/data.py]
    B --> C[Cache<br>data/cache/*.npz]
    C --> D[One run<br>run_lgbm.py / run_dasalc.py]
    E[Suite<br>configs/suites.py] --> D
    D --> F[Result JSON + test scores<br>results/lgbm, results/dasalc]
    F --> G[analyze.py]
    G --> H[Tables<br>results/final/]
    H --> I[report_figures.py<br>and the report]
```

## 1. Loading the data

`src/ltr/data.py` reads the datasets, which are all text files in the same format (SVMlight).
Each line is one query-document pair: a relevance label, a query id and the features.

- The first time a file is read, it is parsed in chunks and saved as an `.npz` file in
  `data/cache/`. Later runs load the cache in seconds.
- Full Istella has no validation split. We hold out a fixed, seeded 10% of its training queries,
  as close as we can get to the paper (whose exact split is not published).
- Only Fold 1 is used for the five-fold datasets (MSLR, MQ2007, MQ2008).

Dataset names used by every script: `MQ2007`, `MQ2008`, `MSLR-WEB10K`, `MSLR-WEB30K`,
`yahoo-set1`, `istella-s`, `istella`.

## 2. The two models

| Model | Code | What it is |
|---|---|---|
| LambdaMART | `scripts/run_lgbm.py` | LightGBM's `lambdarank` objective: gradient-boosted trees trained to rank |
| DASALC | `src/ltr/dasalc.py`, `scripts/run_dasalc.py` | The paper's neural ranker in PyTorch: a feedforward network plus self-attention over each query's list of documents |

`src/ltr/dasalc.py` starts with a step-by-step description of the model and notes where we had to
guess details the paper leaves out (such as the attention head size).

## 3. One run

Each run trains one model on one dataset and writes:

- `results/<lgbm|dasalc>/<dataset>_f1<tag>.json`: the settings, timings and test scores.
- With `--save-scores`: `<same name>_test_scores.npy`, the model's score for every test document.
- With `--save-model`: the trained model (`.lgb.txt` or `.pt`). These are not committed.

The main fields in a result JSON:

| Field | Meaning |
|---|---|
| `args` | Every command-line setting of the run |
| `ndcg@{1,5,10}_{one,zero,skip}` | Test NDCG under the three empty-query rules (section 5) |
| `chosen_trees` (LambdaMART) | Tree count picked on validation |
| `best_vali_ndcg5` (DASALC) | Best validation NDCG@5 reached |
| `epochs_run`, `stopped_by` (DASALC) | How long it trained, and why it stopped: `patience`, `epochs` (hit the cap) or `time_budget` |
| `train_sec`, `predict_ms_per_query` | Training time and scoring speed |
| `device`, `gpu_name` | Where it ran |

## 4. Suites

A suite is a named list of runs in `configs/suites.py`, for example all 12 LambdaMART settings for
WEB30K. `scripts/run_suite.py` runs a suite the same way on a laptop, Colab or Kaggle:

- It detects where it is running and points the scripts at the right data and results folders.
- It skips runs whose result file already exists, so a stopped suite can be restarted.
- On Colab it saves a zip of the results after every run.

Three environment variables override the default folders: `LTR_DATA_ROOT`, `LTR_CACHE_DIR` and
`LTR_RESULTS_DIR`.

## 5. Scoring

`src/ltr/metrics.py` computes NDCG@k by hand, so the definition is clear and testable.

Some queries have no relevant document, so their NDCG is undefined. Tools handle this differently,
and it changes the reported number:

| Rule | Empty queries count as | Used by |
|---|---|---|
| `one` | NDCG = 1 | LightGBM's default |
| `zero` | NDCG = 0 | TF-Ranking (the paper's neural code) |
| `skip` | Left out of the average | **This report** |

Every result stores all three. `results/final/empty_rule.md` shows how much the rule matters.

## 6. Picking models and building the tables

`scripts/analyze.py` reads every result file and writes the tables in `results/final/`.
Models are picked on **validation data only**; test scores never choose anything.

- **LambdaMART:** the grid setting with the best validation NDCG@5.
- **DASALC:** for each noise level (0 and 1.5), the setting with the best average validation NDCG@5
  over its seeds. Its test score is the average over those seeds. "DASALC-ens" averages the seeds'
  scores per document, as the paper does.

Before using a run, `analyze.py` recomputes its NDCG from the saved test scores and checks that it
matches the stored value.

## 7. Where else to look

| Topic | File |
|---|---|
| What each results folder and file-name tag means | `docs/RESULTS.md` |
| Which machine produced each result | `results/final/provenance.md` |
| The ColBERT extension's pipeline | `docs/ISTELLA22_COLBERT.md` |
| Kaggle setup and measured run times | `docs/KAGGLE.md` |
