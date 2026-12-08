# Kaggle setup

Kaggle gives free GPUs (T4 x2; the P100 is retired, about 30 GPU-hours per week) and about 30 GB of RAM per notebook.
These are Kaggle's stated limits, not measured here; check your Settings page.
We need it for jobs that don't fit on the Mac (16 GB RAM), starting with full Istella.

## One-time setup
1. **Phone verification.** Profile picture → **Settings** → **Phone verification**.
   Without this, GPUs and internet in notebooks stay locked.
2. **API token.** Same Settings page → **API** → **Create New Token**. Kaggle shows the token
   and how to install it, either as an environment variable or as a file under `~/.kaggle/`.
   Follow what the page says. Older accounts got a `kaggle.json` download instead.
   Never paste the token into chat or commit it to git.

3. **Test it:**

       PYENV_VERSION=3.11.15 uvx --with six kaggle datasets list -m

   "No datasets found" means the token works. The `--with six` works around a missing dependency in the current kaggle package.
4. **Test a GPU notebook.** **Create → New Notebook**. In the right panel, set **Accelerator** to "GPU T4 x2" or "P100",
   turn **Internet** on, and run `!nvidia-smi`.

## Rules
- Upload our data only as a **private** Kaggle Dataset. All the datasets are for non-commercial use. Istella's licenses allow non-commercial redistribution under the same terms, but MSLR's and Yahoo's terms haven't been checked here, so keep every upload private.
- Your weekly GPU quota and session time limit are shown in Settings. Check them before long runs.

## Job 1: LightGBM on full Istella
Full Istella's training split (7.3M rows) needs about 20 GB RAM at peak, which is more than the Mac has.

What gets uploaded: `data/kaggle/ltr-istella-full/` holds the gzipped `train.txt.gz` and `test.txt.gz`
(about 1.3 GB), a flat copy of the loader and metric code, and `dataset-metadata.json`.
It is git-ignored. Kaggle unzips `.gz` files on upload, so the dataset shows `train.txt` and `test.txt`; the job accepts either form. If the code changes, re-copy it with `cp src/ltr/data.py src/ltr/metrics.py scripts/run_lgbm.py data/kaggle/ltr-istella-full/`.

1. Upload as a **private** dataset (the default; never pass `--public`):

       PYENV_VERSION=3.11.15 uvx --with six kaggle datasets create -p data/kaggle/ltr-istella-full

   Wait until the dataset page shows it as ready. Processing 1.3 GB can take a few minutes.
2. Push and start the job (a CPU script, no GPU needed):

       PYENV_VERSION=3.11.15 uvx --with six kaggle kernels push -p kaggle/istella_lgbm

3. Check progress:

       PYENV_VERSION=3.11.15 uvx --with six kaggle kernels status rohanrajendra12/istella-lgbm

4. When it says complete, download results:

       PYENV_VERSION=3.11.15 uvx --with six kaggle kernels output rohanrajendra12/istella-lgbm -p results/kaggle_istella

Measured on the first run: 26 min loading plus 57 min training (1,342 trees), on 4 CPU cores with 31 GB RAM.
Results: `results/lgbm/istella_f1.json`; log: `results/log_istella_lgbm_kaggle.txt`.
The validation split is a seeded 10% of the official train queries. With seed 0 that is 2,374
validation and 20,845 training queries, close to the paper's 2,318 and 20,901. The paper's exact
queries are not published.

## Job 2: DASALC timing on WEB30K
Measures what one DASALC run costs on a Kaggle GPU, to budget GPU hours for tuning and ensembles.

What gets uploaded: `data/kaggle/ltr-web30k-f1/` holds the gzipped MSLR-WEB30K Fold 1 `train.txt.gz`, `vali.txt.gz`
and `test.txt.gz` (about 0.9 GB; Kaggle unzips them to 4.4 GB), a flat copy of `ltr/__init__.py`, `data.py`, `metrics.py`,
`dasalc.py` and `run_dasalc.py`, and `dataset-metadata.json`. It is git-ignored. If the code changes, re-copy it with
`cp src/ltr/__init__.py src/ltr/data.py src/ltr/metrics.py src/ltr/dasalc.py scripts/run_dasalc.py data/kaggle/ltr-web30k-f1/`
and run `kaggle datasets version -p data/kaggle/ltr-web30k-f1 -m "code update"`.

1. Upload as a **private** dataset:

       PYENV_VERSION=3.11.15 uvx --with six kaggle datasets create -p data/kaggle/ltr-web30k-f1

2. Push and start the job. The metadata must name the GPU (`"machine_shape": "NvidiaTeslaT4"`); `enable_gpu` alone is not
   enough. The P100 is retired, and the first push without a GPU type sat in the queue for 2 hours until it was replaced.

       PYENV_VERSION=3.11.15 uvx --with six kaggle kernels push -p kaggle/web30k_dasalc_timing --accelerator NvidiaTeslaT4

3. Check progress, and read GPU hours used without opening Settings:

       PYENV_VERSION=3.11.15 uvx --with six kaggle kernels status rohanrajendra12/web30k-dasalc-timing
       PYENV_VERSION=3.11.15 uvx --with six kaggle quota

4. When it says complete, download results:

       PYENV_VERSION=3.11.15 uvx --with six kaggle kernels output rohanrajendra12/web30k-dasalc-timing -p results/kaggle_web30k_timing

The job runs four configs one after another in one session (`kaggle/web30k_dasalc_timing/run.py`). The first parses the
text files and writes the `.npz` cache; the others load from it. The cache is deleted at the end so the output is just results.

Measured on the first run (Tesla T4, one of the two GPUs used; 4 CPU cores, 31 GB RAM; torch 2.11 + CUDA 13.0):

| config | settings | load s | median s/epoch | epochs | train min | peak GPU GB | test NDCG@5 |
|---|---|---|---|---|---|---|---|
| `_t_pilot` | hidden 512, 3 layers, noise 0 (checkpoint run) | 310 | 16.8 | 15 (early stop) | 4.2 | 0.46 | 0.4841 |
| `_t_paper` | paper's WEB30K settings: 4 attention layers, 2 heads of size 100, noise 1.5, batch 128 | 8 | 20.0 | 30 (hit the cap) | 10.0 | 0.92 | 0.4427 |
| `_t_h2048` | hidden 2048, defaults otherwise | 8 | 56.6 | 3 (fixed) | 2.8 | 1.23 | 0.4285 |
| `_t_h4096` | hidden 4096, defaults otherwise | 8 | 177.6 | 3 (fixed) | 8.9 | 2.51 | 0.4161 |

Test NDCG@5 uses the `skip` convention for queries with no relevant documents. The h2048 and h4096 rows ran only 3 epochs
to time them, so their NDCG says nothing about those sizes.

- The whole job took 33 min of session time and cost 0.55 GPU hours by `kaggle quota`.
- `_t_pilot` matches the laptop run (`results/dasalc/MSLR-WEB30K_f1_v2_noise0.json`: 0.4849 test NDCG@5, 957 s on MPS).
  Training is 3.8x faster on the T4.
- Load: parsing the text files takes 310 s once per session; loading from the cache takes 8 s.
- `_t_paper` used all 30 epochs (best validation at epoch 25), so 30 epochs may be too few for noise 1.5.
- `_t_paper` leaves out the paper's dropout 0.4. The paper applies it only before the output layer, while our `--dropout`
  adds it after every block, so the two don't match yet.
- GPU memory is not a limit: even hidden 4096 peaks at 2.5 GB of the T4's 15 GB.
- The second push waited about 25 hours in the queue before it ran (pushed Nov 25, started Nov 26 16:43 EST). Plan on
  queue time, not GPU hours, being the bottleneck, and batch many runs into each push.

