"""LambdaMART on the Istella22 test queries, 5-fold CV, with and without ColBERT features.

Feature sets (same LightGBM, same folds, same inner validation split):
  base     Istella22's 220 production features
  colbert  the 5 ColBERTv2 columns (scripts/istella22_colbert_features.py)
  both     all 225

For each official test fold k (queries.test.folds.tar.gz): train on the other 4 folds, minus a
seeded 10% of their queries held out as inner validation; test on fold k.
  1. grid: every (leaves, lr) with seed 0, early stopping on inner-validation NDCG@5
  2. pick the config with the best inner-validation NDCG@5 (the test fold is never looked at)
  3. retrain the chosen config with the other seeds
Writes one JSON per run to <out>/runs/ (per-query test NDCG included) and the chosen config per
(fold, set) to <out>/chosen/. Finished runs are skipped, so rerunning resumes.

  PYENV_VERSION=3.11.15 uv run python scripts/istella22_colbert_cv.py
  ... --smoke     1 fold, 2 configs, 30 trees, writes to <out>_smoke
"""
from __future__ import annotations

import argparse
import gzip
import json
import tarfile
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np

from ltr.data import RAW, RESULTS, load_split
from ltr.metrics import ndcg_per_query

ROOT = Path(__file__).resolve().parents[1]
SETS = ("base", "colbert", "both")
COLBERT_COLS = ["maxsim", "mean_max", "max_max", "coverage", "doc_empty"]


def load_data(features_path: Path, rows_path: Path):
    te = load_split("istella22", "test")
    F = np.load(features_path)
    assert F.shape == (len(te.y), 5), (F.shape, len(te.y))
    assert not np.isnan(F[:, 4]).any(), "ColBERT features missing for some rows"
    # the features are row-aligned with test.svm via the rows file: check the qids agree row by row
    with gzip.open(rows_path, "rt") as f:
        next(f)
        q_rows = np.array([int(line.split()[1]) for line in f], dtype=np.int64)
    assert np.array_equal(q_rows, te.qid), "rows file and test.svm disagree on query order"
    return te, F


def load_folds(qids_in_order: np.ndarray) -> np.ndarray:
    """Fold number (1-5) of each query, in file order."""
    fold_of = {}
    with tarfile.open(RAW / "istella22" / "queries.test.folds.tar.gz") as t:
        for k in range(1, 6):
            for q in t.extractfile(f"./test.queries.fold{k}").read().split():
                assert int(q) not in fold_of, f"query {int(q)} in two folds"
                fold_of[int(q)] = k
    assert set(fold_of) == set(qids_in_order.tolist()), "folds and test queries differ"
    return np.array([fold_of[q] for q in qids_in_order])


def params_for(leaves, lr, seed, min_leaf):
    # as scripts/run_lgbm.py, plus fixed binning seed so one Dataset serves every config and seed
    return dict(objective="lambdarank", metric="ndcg", eval_at=[5, 10], learning_rate=lr,
                num_leaves=leaves, min_data_in_leaf=min_leaf, feature_fraction=0.9,
                bagging_fraction=0.9, bagging_freq=1, lambdarank_truncation_level=20, seed=seed,
                data_random_seed=0, verbose=-1, num_threads=0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", type=Path, default=ROOT / "dist/istella22_colbert/istella22_colbert_features.npy")
    ap.add_argument("--rows", type=Path, default=ROOT / "dist/istella22_test_rows.tsv.gz")
    ap.add_argument("--out", type=Path, default=RESULTS / "istella22_colbert")
    ap.add_argument("--sets", default=",".join(SETS))
    ap.add_argument("--folds", default="1,2,3,4,5")
    ap.add_argument("--leaves", default="63,200,500,1000")
    ap.add_argument("--lrs", default="0.05,0.1")
    ap.add_argument("--seeds", default="0,1,2", help="first seed runs the grid; the rest refit the chosen config")
    ap.add_argument("--min-leaf", type=int, default=50)
    ap.add_argument("--max-trees", type=int, default=3000)
    ap.add_argument("--early-stop", type=int, default=100)
    ap.add_argument("--vali-frac", type=float, default=0.1)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        a.folds, a.leaves, a.lrs, a.seeds, a.max_trees, a.early_stop = "1", "63,200", "0.1", "0,1", 30, 10
        a.out = a.out.with_name(a.out.name + "_smoke")
    sets = a.sets.split(",")
    folds = [int(x) for x in a.folds.split(",")]
    grid = [(int(l), float(r)) for l in a.leaves.split(",") for r in a.lrs.split(",")]
    seeds = [int(s) for s in a.seeds.split(",")]
    (a.out / "runs").mkdir(parents=True, exist_ok=True)
    (a.out / "chosen").mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    te, F = load_data(a.features, a.rows)
    starts = np.r_[0, np.cumsum(te.group)[:-1]]
    q_in_order = te.qid[starts]
    fold_q = load_folds(q_in_order)
    fold_row = np.repeat(fold_q, te.group)
    X_of = {"base": lambda m: te.X[m], "colbert": lambda m: F[m], "both": lambda m: np.hstack([te.X[m], F[m]])}
    names = {"base": [f"f{i + 1}" for i in range(te.X.shape[1])], "colbert": COLBERT_COLS}
    names["both"] = names["base"] + COLBERT_COLS
    print(f"loaded {len(te.y):,} rows, {len(q_in_order):,} queries, folds "
          f"{np.bincount(fold_q)[1:].tolist()} queries, in {time.time() - t0:.0f}s", flush=True)

    for k in folds:
        tr_q = fold_q != k
        rng = np.random.default_rng(1000 + k)  # same inner split for every set, config and seed
        va_q = tr_q & (rng.random(len(fold_q)) < a.vali_frac)
        fit_q = tr_q & ~va_q
        masks = {n: np.repeat(m, te.group) for n, m in (("fit", fit_q), ("vali", va_q), ("test", fold_q == k))}
        groups = {n: te.group[m] for n, m in (("fit", fit_q), ("vali", va_q), ("test", fold_q == k))}
        test_qids = q_in_order[fold_q == k]
        y = {n: te.y[m] for n, m in masks.items()}
        print(f"\n== fold {k}: fit {fit_q.sum()} q / {masks['fit'].sum():,} rows, vali {va_q.sum()} q, "
              f"test {(fold_q == k).sum()} q", flush=True)
        for s in sets:
            X = {n: X_of[s](m) for n, m in masks.items()}
            dfit = vali = None

            def run(leaves, lr, seed):
                nonlocal dfit, vali
                stem = f"{s}_f{k}_l{leaves}_lr{lr}_s{seed}"
                path = a.out / "runs" / f"{stem}.json"
                p = params_for(leaves, lr, seed, a.min_leaf)
                if path.exists():
                    r = json.loads(path.read_text())
                    assert r["params"] == p and r["max_trees"] == a.max_trees, f"{path} has other settings"
                    return r
                if dfit is None:
                    dfit = lgb.Dataset(X["fit"], y["fit"], group=groups["fit"], feature_name=names[s],
                                       params={"min_data_in_leaf": a.min_leaf, "data_random_seed": 0, "verbose": -1})
                    vali = lgb.Dataset(X["vali"], y["vali"], group=groups["vali"], reference=dfit)
                t = time.time()
                m = lgb.train(p, dfit, num_boost_round=a.max_trees, valid_sets=[vali], valid_names=["vali"],
                              callbacks=[lgb.early_stopping(a.early_stop, first_metric_only=True, verbose=False)])
                t_train = time.time() - t
                score = m.predict(X["test"], num_iteration=m.best_iteration)
                per_q = {f"ndcg@{c}": ndcg_per_query(y["test"], score, groups["test"], c) for c in (1, 5, 10)}
                gain = m.feature_importance("gain", iteration=m.best_iteration)
                r = dict(set=s, fold=k, leaves=leaves, lr=lr, seed=seed, params=p, max_trees=a.max_trees,
                         early_stop=a.early_stop, best_iter=m.best_iteration,
                         hit_cap=m.best_iteration >= a.max_trees - a.early_stop,
                         vali_ndcg5=round(m.best_score["vali"]["ndcg@5"], 6),
                         vali_ndcg10=round(m.best_score["vali"]["ndcg@10"], 6),
                         **{f"test_{c}": round(float(np.nanmean(v)), 6) for c, v in per_q.items()},
                         n_fit_q=int(fit_q.sum()), n_vali_q=int(va_q.sum()), n_test_q=int(len(test_qids)),
                         train_s=round(t_train, 1),
                         test_qids=test_qids.tolist(),
                         per_query={c: [round(float(x), 6) for x in v] for c, v in per_q.items()},
                         gain=dict(zip(names[s], [round(float(g), 3) for g in gain])))
                path.write_text(json.dumps(r))
                print(f"  {stem}: {r['best_iter']} trees{' (CAP)' if r['hit_cap'] else ''} in {t_train:.0f}s | "
                      f"vali NDCG@5 {r['vali_ndcg5']:.4f} | test NDCG@5 {r['test_ndcg@5']:.4f}", flush=True)
                return r

            res = [run(l, r, seeds[0]) for l, r in grid]
            best = max(res, key=lambda r: r["vali_ndcg5"])  # ties: first in grid order
            (a.out / "chosen" / f"{s}_f{k}.json").write_text(json.dumps(
                {"set": s, "fold": k, "leaves": best["leaves"], "lr": best["lr"], "vali_ndcg5": best["vali_ndcg5"],
                 "grid": [[r["leaves"], r["lr"], r["vali_ndcg5"]] for r in res]}, indent=1))
            print(f"  -> {s} fold {k}: chosen leaves {best['leaves']} lr {best['lr']}", flush=True)
            for sd in seeds[1:]:
                run(best["leaves"], best["lr"], sd)
            dfit = vali = X = None
    print(f"\nall done in {(time.time() - t0) / 60:.0f} min", flush=True)


if __name__ == "__main__":
    main()
