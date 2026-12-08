"""Short end-to-end check of istella22_colbert_features.py before the long GPU run.

Scores 2 small test queries (144 rows, 25 of them docs without text) in 64-doc chunks:
first run stops after 1 chunk, second run resumes and finishes. This exercises the model,
the device, fp16, the checkpoint files on the output disk and the final checks.
Then compares the result with reference features computed on the laptop (fp32).

  python istella22_colbert_selftest.py --data-dir . --out /content/drive/MyDrive/ltr/istella22_colbert_selftest
  python istella22_colbert_selftest.py --make-ref ...   (laptop: writes the reference file)
Exits non-zero on any mismatch.
"""

import argparse
import gzip
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
QIDS = "45260,84840"
REF = "istella22_colbert_selftest_ref.npz"
# fp16 on GPU vs fp32 on the laptop: per-token cosine max differs by ~1e-3, maxsim sums 32 of them
TOL = {"maxsim": 0.08, "mean_max": 0.005, "max_max": 0.005}
COVERAGE_MAX_CHANGED = 0.05  # coverage is a count share: a token near the 0.5 cutoff may flip


def run(cmd):
    print("$", " ".join(cmd), flush=True)
    r = subprocess.run(cmd)
    if r.returncode:
        raise SystemExit(f"FAILED: exit code {r.returncode}")


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, default=HERE)
    ap.add_argument("--out", type=Path, required=True, help="scratch dir; put it on the disk the real run uses")
    ap.add_argument("--ref", type=Path, default=None, help=f"default: <data-dir>/{REF}")
    ap.add_argument("--make-ref", action="store_true")
    ap.add_argument("--extra", default="", help="extra args for the features script, e.g. '--fp16'")
    args = ap.parse_args()
    ref_p = args.ref or args.data_dir / REF
    script = HERE / "istella22_colbert_features.py"

    marker = args.out / ".selftest"
    if args.out.exists():
        if not marker.exists() and any(args.out.iterdir()):
            raise SystemExit(f"{args.out} is not empty and is not a self-test dir; refusing to delete it")
        shutil.rmtree(args.out)
    args.out.mkdir(parents=True)
    marker.touch()
    base = [sys.executable, str(script), "--data-dir", str(args.data_dir), "--out", str(args.out),
            "--qids", QIDS, "--chunk-docs", "64", "--batch", "32"] + args.extra.split()
    run(base + ["--stop-after-chunks", "1"])
    prog = json.loads((args.out / "progress.json").read_text())
    assert prog["done_chunks"] == 1, prog
    run(base)
    info = json.loads((args.out / "run.json").read_text())
    assert info["resumed"], "second run did not resume from the checkpoint"
    feats = np.load(args.out / "istella22_colbert_features.npy")
    cols = info["columns"]
    rows = np.flatnonzero(~np.isnan(feats[:, 4]))
    got = feats[rows]
    print(f"scored rows: {len(rows)}, empty-doc rows: {int((got[:, 4] == 1).sum())}, "
          f"device {info['device']} ({info['gpu']}), fp16={info['fp16']}, torch {info['torch']}")

    if args.make_ref:
        np.savez(ref_p, rows=rows, feats=got, columns=np.array(cols), qids=np.array(QIDS))
        print(f"wrote {ref_p}")
        return

    ref = np.load(ref_p)
    ok = True
    if not np.array_equal(ref["rows"], rows):
        raise SystemExit("FAILED: different rows scored than in the reference")
    R = ref["feats"]
    if not np.array_equal(np.isnan(R), np.isnan(got)) or not np.array_equal(R[:, 4], got[:, 4]):
        raise SystemExit("FAILED: empty-doc rows differ from the reference")
    m = ~np.isnan(R[:, 0])
    for j, c in enumerate(cols[:3]):
        d = float(np.abs(R[m, j] - got[m, j]).max())
        good = d <= TOL[c]
        ok &= good
        print(f"  {c:9s} max |diff| {d:.4f} (tol {TOL[c]})  {'ok' if good else 'TOO LARGE'}")
    ch = float((np.abs(R[m, 3] - got[m, 3]) > 1e-6).mean())
    good = ch <= COVERAGE_MAX_CHANGED
    ok &= good
    print(f"  coverage  rows changed {ch:.3f} (tol {COVERAGE_MAX_CHANGED})  {'ok' if good else 'TOO MANY'}")
    # per-query ranking by maxsim must match the reference
    qid_of = {}
    with gzip.open(args.data_dir / "istella22_test_rows.tsv.gz", "rt") as f:
        next(f)
        want = set(rows.tolist())
        for line in f:
            r, q, _ = line.split()
            if int(r) in want:
                qid_of[int(r)] = q
    qs = np.array([qid_of[r] for r in rows])
    for q in sorted(set(qs)):
        k = (qs == q) & m
        rho = spearman(R[k, 0], got[k, 0])
        good = rho >= 0.99
        ok &= good
        print(f"  query {q}: {k.sum()} docs, Spearman vs reference {rho:.4f}  {'ok' if good else 'TOO LOW'}")
    if not ok:
        raise SystemExit("SELF-TEST FAILED")
    print("SELF-TEST PASSED")


if __name__ == "__main__":
    main()
