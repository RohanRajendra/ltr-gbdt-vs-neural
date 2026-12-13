# What is in `results/`

Every result in the report is committed here. The trained models are not, because they are too large.

**Start with `results/final/`.** It holds every table the report uses. `facts.md` lists each number
with the file it comes from.

## `results/final/`: the report's tables

Written by `scripts/analyze.py`, except where noted. Don't edit these by hand; rebuild them instead
(see `docs/RUNBOOK.md`, level 2).

| File | What it shows |
|---|---|
| `facts.md` | Every number the report uses, with its source file |
| `main_table.{md,csv}` | Our NDCG@1/5/10 next to the paper's, for every dataset and model |
| `empty_rule.md` | The main results under each rule for queries with no relevant document |
| `significance.md` | Paired t-tests between the models, and the spread across seeds |
| `crossover.{md,csv}` | Dataset traits next to the gap between the two models |
| `per_query.{md,csv}`, `per_query_summary.csv` | Which queries each model wins, and a 50/50 blend of the two |
| `train_size.{csv,png}` | NDCG@5 on WEB30K as the training set grows |
| `list_size.md` | DASALC trained on whole lists vs lists cut to 200 documents |
| `latency.md` | Scoring time per query on one CPU thread |
| `fig_lists_cost.{pdf,png}` | Figure 1 of the report (from `scripts/report_figures.py`) |
| `provenance.md` | Which machine and session produced each result (written by hand) |

## Folders

| Folder | What it holds | Made by |
|---|---|---|
| `lgbm/` | LambdaMART runs | `scripts/run_lgbm.py` |
| `dasalc/` | DASALC runs | `scripts/run_dasalc.py` |
| `kaggle_lgbm_istella_l200/`, `_l500/`, `_l1000/` | LambdaMART on full Istella, one folder per Kaggle job, with its own `results/lgbm/` inside | Kaggle |
| `kaggle_web30k_timing/` | Four short DASALC runs that measured Kaggle GPU speed (see `docs/KAGGLE.md`) | Kaggle |
| `logs/` | One training log per run, with the same name as its result file | `scripts/run_suite.py` |
| `istella22_colbert_nested/` | The ColBERT extension: the main results | `scripts/istella22_colbert_nested.py` |
| `istella22_colbert_nested_kaggle/` | The same experiment on Kaggle with every setting fit; combined results in `merged/` | Kaggle |
| `istella22_colbert/` | An earlier version of the extension, replaced by the nested one | `scripts/istella22_colbert_cv.py` |
| `hand_check_mq2008.json` | The LambdaMART gradient hand check | `scripts/hand_check_lambdas.py` |
| `log_*.txt` (top level) | Logs of the early runs, before `logs/` existed | |

## File names

A run's files are named `<dataset>_f<fold><tag>`, for example `MSLR-WEB30K_f1_p_h512_noise0_s0`:

- `.json`: the settings, timings and test NDCG (fields explained in `docs/PIPELINE.md`)
- `_test_scores.npy`: the model's score for every test document, in test-file order

The tag says which settings the run used. A trailing `_s<n>` is the random seed.

### Tags used in the report

| Tag | Model | Meaning |
|---|---|---|
| `_g_l<leaves>_lr<rate>` | LambdaMART | One point of the settings grid (number of leaves, learning rate) |
| `_es_l31` | LambdaMART | MQ2007 and MQ2008: 31 leaves with early stopping |
| `_frac<f>_s0` | LambdaMART | Trained on a fraction `f` of the training queries (training-size test) |
| `_p_h<size>` | DASALC | The paper's settings, with hidden size `<size>` and noise 1.5 |
| `_p_h512_noise0` | DASALC | The same, without noise |
| `_long_h512`, `_long_h512_noise0` | DASALC | Longer training (more epochs and patience), with and without noise |
| `_long_h512_noise0_full` | DASALC | Trained on whole lists instead of lists cut to 200 documents |
| `_p_best_frac<f>` | DASALC | Best WEB30K setting, trained on a fraction `f` of the queries |
| `_t_*` | DASALC | Kaggle timing runs only |

### Older tags (not used in the report)

These are kept for the record. The report does not use them.

| Tag | What it was |
|---|---|
| No tag (`lgbm/<dataset>_f<fold>.json`) | First LambdaMART pilot: one fixed setting (255 leaves, learning rate 0.05, early stopping) |
| `_prefix_bug`, `_dasalc_prefix_bug` | First DASALC version, with attention in the wrong place (a bug) |
| `_dasalc_fix`, `_dasalc_fix_noise0`, `_fix_noise0`, `_dnn` | After the bug fix, before the model was matched to the paper |
| `_v2_*` | The first paper-matched version, before the final settings |

## NDCG fields

Each result stores NDCG@1, @5 and @10 under three rules for queries with no relevant document:
`_one`, `_zero` and `_skip`. The report uses `_skip`. `docs/PIPELINE.md` explains the rules.
