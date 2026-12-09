"""Build the Kaggle dataset and job folders for the full nested CV (scripts/istella22_colbert_nested.py).

Writes dist/kaggle_istella22_colbert/:
  dataset/    private Kaggle dataset "istella22-colbert-cv": parsed test.svm cache, ColBERT features,
              rows file, official folds, and the code. Data files get a .bin suffix so Kaggle does
              not unpack them on upload.
  kernels/    10 CPU jobs in two rounds of 5 (Kaggle runs at most 5 batch CPU sessions at once):
              round 1 "base" per test fold, round 2 "both,colbert" per test fold.
              Each stops starting runs after 11 h (Kaggle's limit is 12 h) and exits 0 so the
              outputs are kept.

  PYENV_VERSION=3.11.15 uv run python scripts/istella22_colbert_kaggle.py
"""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "dist/kaggle_istella22_colbert"
USER = "rohanrajendra12"
DATASET = "istella22-colbert-cv"

FILES = {  # dataset name -> source
    "istella22_test.npz.bin": ROOT / "data/cache/istella22_test.npz",
    "istella22_colbert_features.npy.bin": ROOT / "dist/istella22_colbert/istella22_colbert_features.npy",
    "istella22_test_rows.tsv.gz.bin": ROOT / "dist/istella22_test_rows.tsv.gz",
    "queries.test.folds.tar.gz.bin": ROOT / "data/raw/istella22/queries.test.folds.tar.gz",
    "ltr_init.py": ROOT / "src/ltr/__init__.py",
    "ltr_data.py": ROOT / "src/ltr/data.py",
    "ltr_metrics.py": ROOT / "src/ltr/metrics.py",
    "istella22_colbert_cv.py": ROOT / "scripts/istella22_colbert_cv.py",
    "istella22_colbert_nested.py": ROOT / "scripts/istella22_colbert_nested.py",
}

RUN_PY = '''"""Kaggle job: Istella22 ColBERT nested CV, test folds {folds}, feature sets {sets}."""
import glob, os, shutil, subprocess, sys  # noqa: E401

FOLDS, SETS = "{folds}", "{sets}"
IN = os.environ.get("KAGGLE_IN", "/kaggle/input")
W = os.environ.get("KAGGLE_WORK", "/kaggle/working")


def find(name):
    hits = sorted(glob.glob(f"{{IN}}/**/{{name}}", recursive=True))
    assert hits, f"{{name}} not found under {{IN}}: attach the {dataset} dataset"
    return hits[0]


code, raw, cache = f"{{W}}/code", f"{{W}}/raw/istella22", f"{{W}}/cache"
for d in (f"{{code}}/ltr", raw, cache):
    os.makedirs(d, exist_ok=True)
for src, dst in (("ltr_init.py", "ltr/__init__.py"), ("ltr_data.py", "ltr/data.py"),
                 ("ltr_metrics.py", "ltr/metrics.py"), ("istella22_colbert_cv.py", "istella22_colbert_cv.py"),
                 ("istella22_colbert_nested.py", "istella22_colbert_nested.py")):
    shutil.copy(find(src), f"{{code}}/{{dst}}")
links = [(find("queries.test.folds.tar.gz.bin"), f"{{raw}}/queries.test.folds.tar.gz"),
         (find("istella22_test.npz.bin"), f"{{cache}}/istella22_test.npz")]
for src, dst in links:
    if not os.path.exists(dst):
        os.symlink(src, dst)
env = dict(os.environ, LTR_DATA_ROOT=f"{{W}}/raw", LTR_CACHE_DIR=cache, LTR_RESULTS_DIR=f"{{W}}/results",
           PYTHONPATH=code)
subprocess.run("nproc; free -g", shell=True)
subprocess.run([sys.executable, "-c", "import sys, lightgbm, numpy, sklearn; print('python', sys.version.split()[0], "
                "'lightgbm', lightgbm.__version__, 'numpy', numpy.__version__, 'sklearn', sklearn.__version__)"])
cmd = [sys.executable, "-u", f"{{code}}/istella22_colbert_nested.py", "--folds", FOLDS, "--sets", SETS,
       "--features", find("istella22_colbert_features.npy.bin"), "--rows", find("istella22_test_rows.tsv.gz.bin"),
       "--out", f"{{W}}/results/istella22_colbert_nested", "--deadline-h", "11"]
if os.environ.get("KSMOKE"):
    cmd.append("--smoke")
try:
    rc = subprocess.call(cmd, env=env)
finally:  # keep only the results in the job output, not the copied code or data links
    for _, dst in links:
        os.unlink(dst)
    shutil.rmtree(f"{{W}}/raw"), shutil.rmtree(cache), shutil.rmtree(code)
print("exit code", rc)  # exit 0 anyway: Kaggle keeps the outputs
'''


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    ds = OUT / "dataset"
    ds.mkdir(parents=True)
    for name, src in FILES.items():
        assert src.exists(), src
        os.link(src, ds / name) if src.stat().st_size > 1 << 24 else shutil.copy(src, ds / name)
    (ds / "dataset-metadata.json").write_text(json.dumps(
        {"title": DATASET, "id": f"{USER}/{DATASET}", "licenses": [{"name": "other"}]}))
    jobs = [(str(k), s) for s in ("base", "both,colbert") for k in range(1, 6)]
    for folds, s in jobs:
        slug = f"istella22-nested-{s.replace(',', '-')}-f{folds}"
        d = OUT / "kernels" / slug
        d.mkdir(parents=True)
        (d / "run.py").write_text(RUN_PY.format(folds=folds, sets=s, dataset=DATASET))
        (d / "kernel-metadata.json").write_text(json.dumps(
            {"id": f"{USER}/{slug}", "title": slug, "code_file": "run.py", "language": "python",
             "kernel_type": "script", "is_private": True, "enable_gpu": False, "enable_internet": False,
             "dataset_sources": [f"{USER}/{DATASET}"], "competition_sources": [], "kernel_sources": []}, indent=1))
    print(f"dataset: {ds} ({sum(f.stat().st_size for f in ds.iterdir()) / 1e9:.2f} GB)")
    print("kernels:", ", ".join(sorted(p.name for p in (OUT / "kernels").iterdir())))


if __name__ == "__main__":
    main()
