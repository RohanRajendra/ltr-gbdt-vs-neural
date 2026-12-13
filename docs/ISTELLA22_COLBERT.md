# Extension: ColBERTv2 scores as LambdaMART features on Istella22

Istella22 is the only dataset here that includes the raw query and document text. This extension
turns ColBERTv2's text matching into five numbers per query-document pair and gives them to
LambdaMART as extra features.

**Result:** adding the five ColBERT features to Istella22's 220 features raises test NDCG@5 from
72.56 to 73.52 (+0.97, 95% CI +0.52 to +1.42). Full results: `results/istella22_colbert_nested/summary.md`.
The report's appendix explains the method.

## What you need

- The Istella22 files in `data/raw/istella22/` (see `docs/DATASETS.md`): `test.svm.gz`,
  `test-svm-docIds.gz`, `queries.test.jsonl.gz`, `queries.test.folds.tar.gz` and `docs.jsonl.gz`
  (25 GB).
- A GPU for step 2. We used Colab (an L4 took 33 minutes to score everything).
- For step 3, a laptop (about 6.5 hours) or a Kaggle account.

All intermediate files go to `dist/`, which is not committed.

## Steps

| Step | Script | Where | Output |
|---|---|---|---|
| 1. Extract the text | `istella22_extract_text.py` | Laptop | Test documents, queries and a row map in `dist/` |
| 2. Score with ColBERT | `istella22_colbert_features.py` (via the Colab notebook) | GPU | `istella22_colbert_features.npy`: 1,501,704 rows × 5 columns |
| 3. Train and test LambdaMART | `istella22_colbert_nested.py` | Laptop or Kaggle | One JSON per run in `results/istella22_colbert_nested/` |
| 4. Summarize | `istella22_colbert_report.py` | Laptop | `summary.md` and `summary.csv` |

### 1. Extract the text

Reads `docs.jsonl.gz` once and keeps only the documents in the test set, cut to their first
180 words. This takes a while because the file is large.

```bash
uv run python scripts/istella22_extract_text.py
```

Add `--max-queries 50 --max-lines 500000` for a quick test first.

### 2. Score with ColBERT (GPU)

The scoring script needs packages that are not project dependencies (`pylate` and pinned versions
of `torch` and `transformers`). The Colab notebook builds a separate environment for them.

1. Make the self-test reference on your laptop (under a minute). The GPU run is later checked
   against it.

   ```bash
   uv run --no-project --python 3.11 --with pylate --with einops python scripts/istella22_colbert_selftest.py --make-ref --data-dir dist --out dist/selftest_tmp
   ```

2. Build the bundle:

   ```bash
   mkdir -p dist/istella22_colbert_bundle
   cp scripts/istella22_colbert_{features.py,selftest.py,setup.sh,requirements.txt,colab.ipynb} dist/istella22_test_{docs,queries}.jsonl.gz dist/istella22_test_rows.tsv.gz dist/istella22_colbert_selftest_ref.npz dist/istella22_colbert_bundle/
   cd dist/istella22_colbert_bundle && shasum -a 256 *.gz *.npz *.py *.sh *.txt > SHA256SUMS && cd ../..
   cd dist && zip -r istella22_colbert_v2.zip istella22_colbert_bundle && cd ..
   ```

3. Upload `dist/istella22_colbert_v2.zip` to a `ltr` folder in your Google Drive.
4. Open `scripts/istella22_colbert_colab.ipynb` in Colab, choose a GPU runtime and run all cells.
   It checks the GPU, runs the self-test (it must print `SELF-TEST PASSED`), scores every pair and
   checks the output. If the session stops, run it again: it resumes from its last checkpoint.
5. Download `ltr/istella22_colbert/` from your Drive into `dist/istella22_colbert/`.

The five features: `maxsim` (the standard ColBERT score), `mean_max`, `max_max`, `coverage` and
`doc_empty`. The top of `istella22_colbert_features.py` defines each one.

### 3. Train and test LambdaMART

LambdaMART is trained three times: with the 220 Istella22 features, with the 5 ColBERT features,
and with all 225. It uses nested 5-fold cross-validation on the official test folds: settings are
chosen using only the four training folds, never the test fold.

```bash
uv run python scripts/istella22_colbert_nested.py --smoke
```

```bash
uv run python scripts/istella22_colbert_nested.py --no-final-all-configs
```

The smoke test takes about a minute. The full run took about 6.5 hours on our laptop. It skips
finished runs, so you can stop and restart it.

`--no-final-all-configs` fits only the chosen settings on the test folds. Without it, every
setting is also fit once for comparison, which takes longer. The main results are the same
either way.

**On Kaggle instead:** `uv run python scripts/istella22_colbert_kaggle.py` builds a private
dataset and 10 CPU jobs in `dist/kaggle_istella22_colbert/` (change the username in the script
first). See `docs/KAGGLE.md` for uploading and pushing. Our Kaggle run also fit every setting,
not just the chosen ones; its merged results are in `results/istella22_colbert_nested_kaggle/merged/`
(+1.21 NDCG@5, the same conclusion).

### 4. Summarize

```bash
uv run python scripts/istella22_colbert_report.py --dir results/istella22_colbert_nested
```

This writes the results table, the significance tests (paired t-test, Wilcoxon and bootstrap
confidence interval) and the chosen setting for each fold.

## Other files

| File | What it is |
|---|---|
| `scripts/istella22_colbert_cv.py`, `results/istella22_colbert/` | An earlier, simpler version that picked settings on a small validation split. Replaced by the nested version |
| `scripts/istella22_colbert_check.py` | A head-to-head test of ColBERTv2 against `jina-colbert-v2` on 100 queries, used to choose the model. ColBERTv2 was kept. Its outputs are not committed |

## Limitation

ColBERTv2 was trained on English text, while Istella22 is Italian, so these features likely
understate what a multilingual model would add.
