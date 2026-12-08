# Phase 1: deploy everything at once (Dec 7 evening, user + agent)

Goal: within about an hour, every Kaggle job is pushed, the laptop grid is running overnight,
and Colab session A has started. **Push all Kaggle kernels before starting Colab.**

Prerequisite: Phase 0 is done and committed. All commands run from the repo root.
`K="PYENV_VERSION=3.11.15 uvx --with six kaggle"` is shorthand only; type the full command
(zsh doesn't split variables).

## Step 1: upload or version the Kaggle datasets (user runs them)
```bash
PYENV_VERSION=3.11.15 uvx --with six kaggle datasets version -p data/kaggle/ltr-web30k-f1 -m "code update"
```
```bash
PYENV_VERSION=3.11.15 uvx --with six kaggle datasets version -p data/kaggle/ltr-istella-full -m "code update"
```
```bash
PYENV_VERSION=3.11.15 uvx --with six kaggle datasets create -p data/kaggle/ltr-yahoo-set1
```
```bash
PYENV_VERSION=3.11.15 uvx --with six kaggle datasets create -p data/kaggle/ltr-istella-s
```
Wait until each dataset page shows "ready" (a few minutes) before pushing kernels that use it.

## Step 2: push all kernels together
| Kernel folder | Type | Why Kaggle |
|---|---|---|
| `kaggle/lgbm_istella_l200` | CPU | Istella needs 31 GB RAM |
| `kaggle/lgbm_istella_l500` | CPU | same |
| `kaggle/lgbm_istella_l1000` | CPU | same |
| `kaggle/dasalc_istella` | GPU T4 | same |
| `kaggle/dasalc_web30k` | GPU T4 | duplicate of Colab A |
| `kaggle/dasalc_yahoo_istellas` | GPU T4 | duplicate of Colab B |

GPU kernels:
```bash
PYENV_VERSION=3.11.15 uvx --with six kaggle kernels push -p kaggle/dasalc_istella --accelerator NvidiaTeslaT4
```
(Repeat for each GPU folder. CPU folders: the same command without `--accelerator`.)

Then record every push time in `results/final/provenance.md` (the agent creates the file).

## Step 3: check that they're queued or running
```bash
PYENV_VERSION=3.11.15 uvx --with six kaggle kernels status rohanrajendra12/dasalc-istella
```
```bash
PYENV_VERSION=3.11.15 uvx --with six kaggle quota
```
If a kernel shows an error within minutes, it's usually a missing dataset or path: read its log
on the website, fix, re-push. Kaggle may run only some GPU kernels at once and queue the rest;
that's expected.

## Step 4: start the laptop overnight grid (agent runs it in the background)
- Run `lgbm_grid_web30k`, then `lgbm_grid_yahoo`, then `lgbm_grid_web10k`, then
  `lgbm_trainfrac_web30k` (it needs the WEB30K winner) and `dasalc_small`.
- Estimate: 4–6 h in total. Laptop on power, sleep off (`caffeinate -i` around the command).

## Step 5: start Colab session A
Follow `03_phase2_colab.md`, session A.

## Done when
- All 6 kernels show queued or running, and push times are recorded.
- The laptop grid is running (the agent has its background task id).
- Colab A is running.
