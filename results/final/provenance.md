# Provenance: where each final result came from

Each suite runs on more than one platform (`scripts/run_suite.py`). The first copy to finish
wins; this file records which one, so every number in the report can be traced.
Times are EST. Code version = the `CODE_VERSION` line printed at the top of each Kaggle log.

## Kaggle kernels (pushed together, Phase 1)
| Kernel | Suite | Type | Pushed | Started | Finished | Status | Used? |
|---|---|---|---|---|---|---|---|
| `rohanrajendra12/lgbm-istella-l200` | `lgbm_istella_l200` | CPU | | | | | |
| `rohanrajendra12/lgbm-istella-l500` | `lgbm_istella_l500` | CPU | | | | | |
| `rohanrajendra12/lgbm-istella-l1000` | `lgbm_istella_l1000` | CPU | | | | | |
| `rohanrajendra12/dasalc-istella` | `dasalc_istella` | GPU T4 | | | | | |
| `rohanrajendra12/dasalc-web30k` | `dasalc_web30k` | GPU T4 | | | | | |
| `rohanrajendra12/dasalc-yahoo-istellas` | `dasalc_yahoo_istellas` | GPU T4 | | | | | |

## Colab sessions
| Session | Suite | Started | Finished | Used? |
|---|---|---|---|---|
| A | `dasalc_web30k` | | | |
| B | `dasalc_yahoo_istellas` | | | |
| C | `dasalc_trainfrac_web30k` | | | |

## Laptop (M4)
| Suite | Started | Finished | Notes |
|---|---|---|---|
| `lgbm_grid_web30k` | Dec 7, 20:59 | | |
| `lgbm_grid_yahoo` | | | |
| `lgbm_grid_web10k` | | | |
| `lgbm_trainfrac_web30k` | | | needs the WEB30K grid winner |
| `dasalc_small` | | | MPS |
