# Compute runbook: laptop vs Colab vs Kaggle

## What runs where
| Machine | Strengths | Limits | Use it for |
|---|---|---|---|
| Laptop (M4, 16 GB, MPS GPU) | always available, data already local | 16 GB RAM; MPS is ~3.8× slower than a T4 | LightGBM grids (CPU), small DASALC runs, analysis |
| Colab free (T4, ~12.7 GB RAM) | starts in minutes | session ends without warning; files are wiped when it ends; data is re-uploaded each time | **main GPU path**: WEB30K, Yahoo, Istella-S DASALC; ColBERTv2 |
| Kaggle (T4 ×2, 31 GB RAM, 4 CPU) | large RAM; runs unattended; outputs kept | **queue waited ~25 h**; 12 h session cap; ~30 GPU h/week (`kaggle quota`) | **only option for full Istella** (needs ~20 GB RAM); duplicate of every Colab job |

## Rules
- Push all Kaggle kernels **at the same time and early** (Phase 1). Never wait for one before
  pushing the next.
- The same suite runs on all three machines via `scripts/run_suite.py <suite>`, so if one
  platform fails, run the job on another. The first copy to finish wins; record which in
  `results/final/provenance.md`.
- Colab: after **every** config the runner refreshes `outputs.zip`. Download it when the session
  ends (or every hour, if it's long). A disconnect loses only the config that was running.

## Measured costs (from `docs/KAGGLE.md`, T4)
| Job | Time |
|---|---|
| Parse WEB30K F1 text | 310 s once per session (8 s from the `.npz` cache) |
| DASALC WEB30K, hidden 512 | 17–20 s/epoch |
| DASALC WEB30K, hidden 2048 / 4096 | 57 / 178 s/epoch |
| LightGBM full Istella, 255 leaves, 1342 trees (Kaggle CPU) | load 26 min + train 57 min |
| LightGBM WEB30K on laptop, 255 leaves | ~4 min |
| GPU memory | ≤ 2.5 GB even at hidden 4096; not a limit |

## Data to upload
| Data | Upload file | Size | Fits on Colab? |
|---|---|---|---|
| MSLR-WEB30K Fold 1 | `data/kaggle/ltr-web30k-f1/` (gz) | 0.9 GB | yes |
| Yahoo Set 1 | `set1.*.txt` gzipped | ~0.45 GB | yes |
| Istella-S | `sample/*.txt` gzipped | ~0.5 GB | yes (~1.8 GB in RAM) |
| Istella full | `data/kaggle/ltr-istella-full/` | 1.3 GB | **no** (RAM); Kaggle only |
| Istella22 test candidates + text (stretch) | made in `06_stretch_colbert.md` | ~0.5–1 GB | yes |

Kaggle unzips `.gz` on upload; the job scripts accept either form.

## Colab session checklist
1. Runtime → Change runtime type → **T4 GPU**. Run `!nvidia-smi`.
2. Upload `code.zip` (built by `scripts/make_bundle.sh`) and the suite's data zip; unzip.
3. Run the suite cell. Keep the tab open; Colab drops idle sessions.
4. When it ends or near the time limit: **download `outputs.zip`** before closing.
5. Locally: `unzip outputs.zip -d results/` (the runner's paths are relative to `results/`),
   then ask the agent to check it.

## Kaggle checklist
- Upload or version datasets: `kaggle datasets create -p <dir>` (first time) or
  `kaggle datasets version -p <dir> -m "code update"`. Datasets are always **private**.
- Push: `kaggle kernels push -p kaggle/<job> --accelerator NvidiaTeslaT4` (GPU jobs only).
- Status: `kaggle kernels status rohanrajendra12/<job>`; quota: `kaggle quota`.
- Output: `kaggle kernels output rohanrajendra12/<job> -p results/kaggle_<job>`.
