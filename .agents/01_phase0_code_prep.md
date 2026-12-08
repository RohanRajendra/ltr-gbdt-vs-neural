# Phase 0: code prep and packaging (Dec 7, ~3 h, agent)

Goal: every remaining job can be launched with one command on the laptop, Colab or Kaggle,
and every job saves what Phase 3 needs (scores, models), so there are no re-runs.

## 0. Start from a clean tree
The timing work is committed (`8bee798`). Run `git status`; if anything is uncommitted, list it
for the user with a suggested commit before changing code.

## 1. `scripts/run_lgbm.py`
- `--max-trees 1000` and `--eval-trees 300,500,1000`: train once with no early stopping, then
  score vali and test at each tree count with `predict(num_iteration=k)`. Store all of them in the
  JSON; also store `chosen_trees`, the count with the best vali NDCG@5.
- `--save-scores`: write `<out>_test_scores.npy` (float32, file order) at `chosen_trees`.
- `--save-model`: write `<out>.lgb.txt`. Only used for the chosen grid winner.
- `--train-frac F --frac-seed 0`: keep a seeded fraction of the **training queries**.
  Vali and test stay whole.
- `--tag` for file names (grid runs must not overwrite each other).
- Keep the old defaults working, so existing results stay reproducible.

## 2. `scripts/run_dasalc.py` and `src/ltr/dasalc.py`
- `--out-dropout 0.4`: dropout only before the output layer (the paper's place), separate from
  the per-block `--dropout`. Add a test for it in `tests/test_dasalc.py`.
- `--save-scores` (test scores `.npy`) and `--save-model` (`state_dict` `.pt`, small).
- `--train-frac` / `--frac-seed`, as above.
- `--seed` must change the torch seed **and** the batch-shuffle rng, and appear in the tag.
- `--time-budget-min M`: stop training cleanly after M minutes and still evaluate and save.
  This protects Colab and Kaggle sessions from timing out.

## 3. Shared runner `scripts/run_suite.py <suite> [--only NAME] [--smoke]`
- `SUITES` is a dict in `configs/suites.py`: name → list of `(tag, script, args)`.
- It detects the environment: `/kaggle/working` → Kaggle, `/content` → Colab, else the laptop.
  On Kaggle or Colab it finds the data under `/kaggle/input/**` or `/content/data`, symlinks it into
  the layout `data.py` expects, and sets `LTR_DATA_ROOT`, `LTR_RESULTS_DIR` and `LTR_CACHE_DIR`.
  This generalises `kaggle/web30k_dasalc_timing/run.py`.
- After **each** config, it rewrites `outputs.zip` (results JSON, `.npy`, `.pt`, logs; never the
  cache). It skips a config whose JSON already exists, so a re-run resumes.
- `--smoke`: 1 epoch, or 20 trees, on 200 queries, to test every config fast.
- Arguments go as a list, never through a shell string (the zsh splitting bug).

## 4. Suites to define (Phase 1 and 2 run these)
"Paper config" = `--attn-layers 4 --heads 2 --head-size 100 --noise 1.5 --batch 128
--list-size 200 --out-dropout 0.4` (the settings in `docs/KAGGLE.md` Job 2).

| Suite | Where | Configs |
|---|---|---|
| `lgbm_grid_web30k`, `lgbm_grid_yahoo`, `lgbm_grid_web10k` | laptop | leaves {200,500,1000} × lr {0.01,0.05,0.1,0.5}, eval 300/500/1000 trees; save scores + model of the vali winner |
| `lgbm_trainfrac_web30k` | laptop | grid-winner params at train frac 0.1, 0.3 |
| `lgbm_istella_l200`, `_l500`, `_l1000` | Kaggle CPU, 3 kernels | leaves fixed, lr {0.05, 0.1}, eval 300/500/1000 |
| `dasalc_web30k` | Colab A + Kaggle dup | paper config hidden 512 (60 ep); paper h1024 (40 ep); paper h2048 (30 ep); paper with noise 0 (40 ep); then the paper config at seeds 1, 2 |
| `dasalc_yahoo_istellas` | Colab B + Kaggle dup | paper config seeds 0,1,2 on Yahoo (log1p auto-off) and on Istella-S |
| `dasalc_istella` | Kaggle GPU only | paper config seeds 0,1,2, 30 epochs, time budget 9 h total |
| `dasalc_trainfrac_web30k` | Colab C | best WEB30K config at frac 0.1, 0.3 |
| `dasalc_small` | laptop | paper config on MQ2007 and MQ2008 (fold 1), WEB10K (seed 0) — crossover points |

Every DASALC config uses `--save-scores --save-model`.

## 5. Bundles and Kaggle packaging
- `scripts/make_bundle.sh`: builds `dist/code.zip` (src, scripts, configs) and one data zip per
  suite in `dist/` (git-ignored; add `dist/` to `.gitignore`).
- Kaggle datasets (private): re-version `ltr-web30k-f1` and `ltr-istella-full` with the new code.
  Create `ltr-yahoo-set1` and `ltr-istella-s`. Each holds data plus a flat code copy, like now.
- Kaggle kernels: one folder per suite under `kaggle/<suite>/` with `run.py`, a 5-line wrapper that
  calls `run_suite.py <suite>`, and `kernel-metadata.json` (GPU ones: `"machine_shape":
  "NvidiaTeslaT4"`, `"enable_gpu": true`; CPU ones: `false`).
- `notebooks/colab_runner.ipynb`: cells for GPU check → upload/unzip code and data → run suite →
  `files.download('outputs.zip')`. A cell at the top states which suite to run.

## Done when
- `PYENV_VERSION=3.11.15 uv run pytest -q` passes.
- `run_suite.py <each suite> --smoke` passes on the laptop (Istella suites smoke-test on Istella-S).
- `dist/` bundles exist, and their sizes are listed for the user.
- Give the user paste-ready commit commands for the code (not `dist/`, not data).
