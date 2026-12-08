# 00 — Project overview and rules (read this first)

## Goal
CS6140 term project (Track 1: replicate and critique). Reproduce Qin et al., ICLR 2021,
"Are Neural Rankers still Outperformed by Gradient Boosted Decision Trees?". It compares
LambdaMART (LightGBM) with their neural model DASALC. Then a stretch extension: ColBERTv2
scores as LambdaMART features on Istella22.

**Final report due: Dec 9.** Every new number must exist by **Dec 8, 8 pm**. After that,
only analysis and writing.

## Rules (non-negotiable)
1. **Claude never commits or pushes.** After each step, list the files to commit and a
   suggested message as paste-ready commands, each in its own `bash` block:
   `git add <files>` then `git commit -m "..."`. The user commits; then verify with `git log`.
2. **The user writes the report.** The agent agrees the structure, drafts each section for
   the user to rewrite, handles all LaTeX, and checks every number (see `05_phase4_report_support.md`).
3. Keep replies short, plain and one topic at a time. Don't assume; ask.
4. Call out any job longer than ~5 min before running it.

## Environment gotchas
- Prefix every `uv` command with `PYENV_VERSION=3.11.15` (a pyenv shim breaks `uv` otherwise).
- The shell is **zsh**: `$args` is NOT split into words. Write arguments out, or use `${=args}`.
- Kaggle CLI: `PYENV_VERSION=3.11.15 uvx --with six kaggle ...` (the `six` dependency is missing).
- Kaggle GPU kernels need `"machine_shape": "NvidiaTeslaT4"` in `kernel-metadata.json`
  (the P100 is retired; without it the job sits in the queue).
- The data lives in OneDrive, linked as `data/raw` (git-ignored). The `.npz` cache is in `data/cache`.
- LightGBM on macOS needs `brew install libomp` (already done).

## Where things are
| Path | What |
|---|---|
| `src/ltr/data.py` | loader (chunked parse, cache, Istella 10% validation split), `RAW/CACHE/RESULTS` env overrides |
| `src/ltr/metrics.py` | NDCG@k, empty-query rules `one` / `zero` / `skip` |
| `src/ltr/dasalc.py` | paper-matched DASALC + softmax loss; `tests/test_dasalc.py` |
| `scripts/run_lgbm.py`, `scripts/run_dasalc.py` | one run → `results/{lgbm,dasalc}/*.json` |
| `scripts/hand_check_lambdas.py` | LambdaMART gradients by hand vs LightGBM |
| `kaggle/istella_lgbm/`, `kaggle/web30k_dasalc_timing/` | existing Kaggle job folders (pattern to copy) |
| `docs/KAGGLE.md` | Kaggle commands plus measured T4 timings |
| `results/README.md` | what the result-file tags mean (`_prefix_bug`, `_fix`, `_v2`) |
| `tex/checkpoint.tex` | report style to copy (proposal formatting) |
| `docs/papers/` | all cited papers (Qin et al. PDF included) |

## Status (Dec 7)
- LightGBM, one fixed setting, on every dataset except Istella22 (NDCG@5, skip rule):
  WEB30K 49.6 (paper 49.7), Yahoo 74.8 (74.2), Istella 70.4 (71.2).
- DASALC (paper-matched, hidden 512, no noise): WEB30K 48.5 (the paper's no-noise version is 50.5); WEB10K 45.5.
- The hand check passes. The checkpoint was submitted (`docs/checkpoint.pdf`).
- The Kaggle T4 timing job is committed (`8bee798`).
- Open question: which empty-query rule the paper used. `skip` fits WEB30K; TF-Ranking uses `zero`.

## Phases (one file each)
| File | When | Who |
|---|---|---|
| `compute_runbook.md` | reference | — |
| `01_phase0_code_prep.md` | Dec 7, ~3 h | agent |
| `02_phase1_deploy.md` | Dec 7 evening | user + agent |
| `03_phase2_colab.md` | Dec 7 night – Dec 8 | user + agent |
| `04_phase3_analysis.md` | Dec 8 | agent |
| `05_phase4_report_support.md` | Dec 8 night – Dec 9 | user writes, agent assists |
| `06_stretch_colbert.md` | go/no-go Dec 8 noon | user + agent |

**Order matters:** all Kaggle jobs are pushed together in Phase 1, before any Colab work,
because the Kaggle queue has waited ~25 h. Colab is the main GPU path; Kaggle is the duplicate.
