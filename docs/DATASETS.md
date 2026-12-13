# Getting the datasets

The datasets are not in this repo. All of them are free for non-commercial use, but each has its
own license that you accept before downloading. Don't commit them or upload them anywhere public.

## Which datasets you need

| Dataset | Used for | Download size |
|---|---|---|
| MSLR-WEB30K | Main comparison | 3.7 GB |
| MSLR-WEB10K | Main comparison | 1.2 GB |
| Yahoo! LTR Challenge, Set 1 | Main comparison | 441 MB |
| Istella (full) | Main comparison | 1.3 GB |
| Istella-S | Main comparison | 470 MB |
| MQ2007, MQ2008 (LETOR 4.0) | Main comparison | 65 MB, 15 MB |
| Istella22 | ColBERT extension only | 26.5 GB |

To try the code first, start with MQ2008: it is the smallest and every script runs on it.

## Where to put them

Put every downloaded archive directly in `data/raw/`. If you keep large files somewhere else (an
external drive, for example), make `data/raw` a link to that folder:

```bash
ln -s /path/to/your/datasets data/raw
```

The extraction script expects the file names given in the steps below. If a download has a
different name, rename it.

## Download steps

### MSLR-WEB10K and MSLR-WEB30K

1. Open https://www.microsoft.com/en-us/research/project/mslr/.
2. Read and accept the online agreement linked on the page.
3. Download both datasets from the OneDrive links. Save them as `MSLR-WEB10K.zip` and `MSLR-WEB30K.zip`.

The extraction script checks their MD5 checksums against the ones on the page.

### MQ2007 and MQ2008 (LETOR 4.0)

1. Open https://www.microsoft.com/en-us/research/project/letor-learning-rank-information-retrieval/letor-4-0/.
2. Read and accept the online agreement linked on the page.
3. Open the OneDrive folder linked on the page and download `MQ2007.rar` and `MQ2008.rar`.
   You don't need the `-semi`, `-agg` or `-list` versions.

### Yahoo! Learning to Rank Challenge (Set 1)

1. Open https://huggingface.co/datasets/YahooResearch/Yahoo-Learning-to-Rank-Challenge.
2. Log in to Hugging Face and accept the dataset's terms.
3. Under **Files and versions**, download the 441 MB archive (currently named `dataset (6).tgz`) and
   `README.md`.
4. Rename them to `yahoo-ltrc-c14-dataset.tgz` and `readme-yahoo-ltrc-c14-dataset.md`.

### Istella (full) and Istella-S

Both are on https://www.istella.ai/datasets/, as "Istella LETOR" and "Istella-S LETOR".

1. Open each dataset's page.
2. Tick the box to accept the license, then download.
3. Save them as `istella-letor.tar.gz` and `istella-s-letor.tar.gz`.

### Istella22 (only for the ColBERT extension)

1. Open https://www.istella.ai/datasets/istella22-dataset/.
2. Tick the box to accept the license, then download the dataset. Save it as `istella22.tar.gz`.
3. On the same page, download the optional supplement `test-svm-docIds.gz` (7.7 MB). The extension
   needs it to match each test row to its document text.

If a download is not available on the site, contact the dataset's owners to request access.

## Extract

From the repo root:

```bash
./scripts/extract_datasets.sh
```

This checks the MSLR checksums and unpacks each archive into its own folder under `data/raw/`.
It is safe to run again: finished datasets are skipped. Istella22's inner `.gz` files stay
compressed, because the code reads them as they are.

The script is written for macOS (it uses `md5` and `bsdtar`, which come with macOS). On Linux,
change `md5 -q "$1"` in the script to `md5sum "$1" | cut -d' ' -f1`, and install `bsdtar`
(package `libarchive-tools`).

After extracting, `data/raw/` should contain:

```
data/raw/
├── MSLR-WEB10K/Fold1 … Fold5/   train.txt, vali.txt, test.txt
├── MSLR-WEB30K/Fold1 … Fold5/
├── MQ2007/Fold1 … Fold5/
├── MQ2008/Fold1 … Fold5/
├── yahoo/                        set1.train.txt, set1.valid.txt, set1.test.txt, …
├── istella/full/                 train.txt, test.txt
├── istella-s/sample/             train.txt, vali.txt, test.txt
└── istella22/                    train.svm.gz, valid.svm.gz, test.svm.gz, docs.jsonl.gz,
                                  queries.test.jsonl.gz, queries.test.folds.tar.gz, test-svm-docIds.gz, …
```

## Notes

- Full Istella has no validation split. The code holds out a seeded 10% of its training queries
  (see `docs/PIPELINE.md`).
- The first time a dataset is read, it is parsed and cached in `data/cache/`, which can take
  several minutes for the large ones.
