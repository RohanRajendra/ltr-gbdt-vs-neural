# Provenance: where each final result came from

Each suite runs on more than one platform (`scripts/run_suite.py`). The first copy to finish
wins; this file records which one, so every number in the report can be traced.
Times are EST. Code version = the `CODE_VERSION` line printed at the top of each Kaggle log.

## Kaggle kernels (pushed together, Phase 1)
| Kernel | Suite | Type | Pushed | Started | Finished | Status | Used? |
|---|---|---|---|---|---|---|---|
| `rohanrajendra12/lgbm-istella-l200` | `lgbm_istella_l200` | CPU | Dec 7, 23:40 (first push 23:27 failed: old dataset version) | | Dec 8, ~01:45 | complete | yes: `results/kaggle_lgbm_istella_l200/` |
| `rohanrajendra12/lgbm-istella-l500` | `lgbm_istella_l500` | CPU | Dec 7, 23:40 (first push 23:27 failed: old dataset version) | | Dec 8 (154 min run) | complete | yes: `results/kaggle_lgbm_istella_l500/` |
| `rohanrajendra12/lgbm-istella-l1000` | `lgbm_istella_l1000` | CPU | Dec 7, 23:40 (first push 23:27 failed: old dataset version) | | Dec 8 (186 min run) | complete | yes: `results/kaggle_lgbm_istella_l1000/`; **grid winner l1000 lr0.05** (vali 71.62, test 71.16) |
| `rohanrajendra12/dasalc-istella` | `dasalc_istella` | GPU T4 | Dec 7, 23:25 (may have the old dataset version) | | | error | no: Colab D and E4 used |
| `rohanrajendra12/dasalc-web30k` | `dasalc_web30k` | GPU T4 | Dec 7, 23:25 | | | complete | no: Colab A used; output not downloaded |
| `rohanrajendra12/dasalc-yahoo-istellas` | `dasalc_yahoo_istellas` | GPU T4 | not pushed: 23:25 refused, max 2 GPU sessions | | | | |

## Colab sessions
| Session | Suite | Started | Finished | Used? |
|---|---|---|---|---|
| A | `dasalc_web30k` | Dec 7, ~23:45 | Dec 8, ~01:41 | yes (T4) |
| B | `dasalc_yahoo_istellas` (+ WEB30K noise-0 seeds 1, 2) | Dec 8, ~02:30 | Dec 8, ~04:29 (stopped by hand) | yes (T4): noise 0 x 3 seeds on Yahoo and Istella-S, Yahoo noise 1.5 seed 0; the rest superseded by E |
| D | `dasalc_istella` | Dec 8, ~02:10 | Dec 8, ~03:34 | yes (L4); all 6 runs hit or nearly hit the 30-epoch cap |
| E1 | `dasalc_long_web30k` (L4) | Dec 8, ~05:50 | h512 runs Dec 8, 09:23; h1024 still running at 09:42 | yes (L4): 6 h512 runs, all stopped by patience |
| E2 | `dasalc_long_yahoo` (L4) | Dec 8, ~05:50 | Dec 8, 08:09 | yes (L4): all 6 stopped by patience; supersedes B's Yahoo runs |
| E3 | `dasalc_long_istella_s` (L4) | Dec 8, ~05:50 | Dec 8, 09:19 | yes (L4): all 6 stopped by patience; supersedes B's Istella-S runs |
| E4 | `dasalc_long_istella` (L4) | Dec 8, ~05:46 | Dec 8, 08:29 | yes (L4): all 6 stopped by patience; supersedes D |
| F | `dasalc_fulllist_web30k_s{0,1,2}` (whole training lists) | Dec 8, ~11:15 | Dec 8, 12:43 | yes (L4): seeds 0, 1 in parallel (finished 11:55); seed 2 ran out of GPU memory beside them and was rerun alone (12:43) |
| C | `dasalc_trainfrac_web30k` | Dec 8, ~01:45 | Dec 8, ~02:00 | yes (T4); used A's noise-0 config |

## Laptop (M4)
| Suite | Started | Finished | Notes |
|---|---|---|---|
| `lgbm_grid_web30k` | Dec 7, 20:59 | Dec 8, 00:03 | winner l1000 lr0.01, 1000 trees |
| `lgbm_grid_yahoo` | Dec 8, 00:03 | Dec 8, 01:06 | winner l1000 lr0.01, 1000 trees |
| `lgbm_grid_web10k` | Dec 8, 01:06 | Dec 8, 01:43 | winner l200 lr0.01, 1000 trees |
| `lgbm_trainfrac_web30k` | Dec 8, 01:43 | Dec 8, 01:56 | needs the WEB30K grid winner |
| `dasalc_small` | Dec 8, 01:56 | Dec 8, 02:19 | MPS; noise 0 and paper config |
| `lgbm_small` | Dec 8, ~09:52 | Dec 8, ~09:52 | MQ2007/MQ2008 original setting (31 leaves, early stopping) rerun with saved scores; same NDCG as before |
| `lgbm_grid_istella_s` | Dec 8, ~09:53 | Dec 8, ~10:40 | winner l1000 lr0.05, 1000 trees (test 71.93) |

Session E ran the four `dasalc_long_*` suites in parallel on one L4 (`notebooks/colab_E_all_long_parallel.ipynb`,
one suite loading at a time). Earlier attempts that morning were cut off by Colab (no L4 capacity), not by the code.
Its train/epoch times are not comparable with single-suite runs (`run_note` in each JSON).
