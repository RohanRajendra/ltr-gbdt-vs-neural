"""Nested-CV version of scripts/istella22_colbert_cv.py: settings chosen on ~1,760 queries, not 174.

For each official test fold k and feature set:
  inner: for every (leaves, lr) and every other fold j, train on the 3 remaining folds with early
         stopping on fold j (seed 0). Score = mean over the 4 j of the best NDCG@5 on fold j.
  choose the config with the best score; trees = mean of its 4 early-stopping points.
  final: train on all 4 training folds with that config and tree count, once per seed; test on k.
         With --final-all-configs (default) every config is also fit once (seed 0) so the report
         can show how much the choice matters; only the chosen config enters the main table.
Test fold k is never used to choose anything. Output has the same layout as istella22_colbert_cv.py
(runs/, chosen/) plus inner/, so scripts/istella22_colbert_report.py --dir <out> summarizes it.
Finished runs are skipped, so rerunning resumes.

  PYENV_VERSION=3.11.15 uv run python scripts/istella22_colbert_nested.py
  ... --smoke     1 test fold, 2 configs, 30 trees, writes to <out>_smoke
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np

from istella22_colbert_cv import COLBERT_COLS, ROOT, SETS, load_data, load_folds, params_for
from ltr.data import RESULTS
from ltr.metrics import ndcg_per_query


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", type=Path, default=ROOT / "dist/istella22_colbert/istella22_colbert_features.npy")
    ap.add_argument("--rows", type=Path, default=ROOT / "dist/istella22_test_rows.tsv.gz")
    ap.add_argument("--out", type=Path, default=RESULTS / "istella22_colbert_nested")
    ap.add_argument("--sets", default=",".join(SETS))
    ap.add_argument("--folds", default="1,2,3,4,5")
    ap.add_argument("--leaves", default="7,15,63,200,500,1000")
    ap.add_argument("--lrs", default="0.05,0.1")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--min-leaf", type=int, default=50)
    ap.add_argument("--max-trees", type=int, default=3000)
    ap.add_argument("--early-stop", type=int, default=100)
    ap.add_argument("--no-final-all-configs", action="store_true")
    ap.add_argument("--deadline-h", type=float, default=None,
                    help="start no new run after this many hours, then exit 0 (Kaggle's 12 h session limit)")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        a.folds, a.leaves, a.lrs, a.seeds, a.max_trees, a.early_stop = "1", "15,63", "0.1", "0,1", 30, 10
        a.out = a.out.with_name(a.out.name + "_smoke")
    sets = a.sets.split(",")
    folds = [int(x) for x in a.folds.split(",")]
    grid = [(int(l), float(r)) for l in a.leaves.split(",") for r in a.lrs.split(",")]
    seeds = [int(s) for s in a.seeds.split(",")]
    for d in ("inner", "runs", "chosen"):
        (a.out / d).mkdir(parents=True, exist_ok=True)

    t0 = time.time()

    def out_of_time():
        if a.deadline_h and time.time() - t0 > a.deadline_h * 3600:
            print(f"\nDEADLINE: {a.deadline_h} h reached, stopping; rerun to resume", flush=True)
            return True
        return False

    te, F = load_data(a.features, a.rows)
    starts = np.r_[0, np.cumsum(te.group)[:-1]]
    q_in_order = te.qid[starts]
    fold_q = load_folds(q_in_order)
    X_of = {"base": lambda m: te.X[m], "colbert": lambda m: F[m], "both": lambda m: np.hstack([te.X[m], F[m]])}
    names = {"base": [f"f{i + 1}" for i in range(te.X.shape[1])], "colbert": COLBERT_COLS}
    names["both"] = names["base"] + COLBERT_COLS
    print(f"loaded {len(te.y):,} rows, {len(q_in_order):,} queries in {time.time() - t0:.0f}s", flush=True)

    def part(qmask, s):
        rows = np.repeat(qmask, te.group)
        return X_of[s](rows), te.y[rows], te.group[qmask]

    def dataset(X, y, g, s):
        return lgb.Dataset(X, y, group=g, feature_name=names[s],
                           params={"min_data_in_leaf": a.min_leaf, "data_random_seed": 0, "verbose": -1})

    for k in folds:
        others = [j for j in range(1, 6) if j != k]
        test_q = fold_q == k
        test_qids = q_in_order[test_q]
        print(f"\n== test fold {k}", flush=True)
        for s in sets:
            # ---- inner: every config on every inner split
            inner = {c: [] for c in grid}
            for j in others:
                todo = []
                for leaves, lr in grid:
                    path = a.out / "inner" / f"{s}_f{k}_v{j}_l{leaves}_lr{lr}.json"
                    p = params_for(leaves, lr, seeds[0], a.min_leaf)
                    if path.exists():
                        r = json.loads(path.read_text())
                        assert r["params"] == p and r["max_trees"] == a.max_trees, f"{path} has other settings"
                        inner[(leaves, lr)].append(r)
                    else:
                        todo.append((leaves, lr, p, path))
                if not todo:
                    continue
                fit_q = (fold_q != k) & (fold_q != j)
                dfit = dataset(*part(fit_q, s), s)
                Xv, yv, gv = part(fold_q == j, s)
                dva = lgb.Dataset(Xv, yv, group=gv, reference=dfit)
                for leaves, lr, p, path in todo:
                    if out_of_time():
                        return
                    t = time.time()
                    m = lgb.train(p, dfit, num_boost_round=a.max_trees, valid_sets=[dva], valid_names=["vali"],
                                  callbacks=[lgb.early_stopping(a.early_stop, first_metric_only=True, verbose=False)])
                    r = dict(set=s, fold=k, vali_fold=j, leaves=leaves, lr=lr, params=p, max_trees=a.max_trees,
                             best_iter=m.best_iteration, vali_ndcg5=round(m.best_score["vali"]["ndcg@5"], 6),
                             vali_ndcg10=round(m.best_score["vali"]["ndcg@10"], 6), train_s=round(time.time() - t, 1))
                    path.write_text(json.dumps(r))
                    inner[(leaves, lr)].append(r)
                    print(f"  inner {s} f{k} v{j} l{leaves} lr{lr}: {r['best_iter']} trees in {r['train_s']:.0f}s, "
                          f"vali NDCG@5 {r['vali_ndcg5']:.4f}", flush=True)
                dfit = dva = Xv = None
            score = {c: float(np.mean([r["vali_ndcg5"] for r in rs])) for c, rs in inner.items()}
            trees = {c: max(1, int(round(np.mean([r["best_iter"] for r in rs])))) for c, rs in inner.items()}
            best = max(grid, key=lambda c: score[c])  # ties: first in grid order
            (a.out / "chosen" / f"{s}_f{k}.json").write_text(json.dumps(
                {"set": s, "fold": k, "leaves": best[0], "lr": best[1], "vali_ndcg5": score[best],
                 "trees": trees[best], "grid": [[c[0], c[1], score[c], trees[c]] for c in grid]}, indent=1))
            print(f"  -> {s} fold {k}: chosen leaves {best[0]} lr {best[1]}, {trees[best]} trees "
                  f"(inner NDCG@5 {score[best]:.4f})", flush=True)

            # ---- final fits on all 4 training folds, tested on fold k
            jobs = [(best, sd) for sd in seeds]
            if not a.no_final_all_configs:
                jobs += [(c, seeds[0]) for c in grid if c != best]
            dtr = Xte = None
            for (leaves, lr), sd in jobs:
                path = a.out / "runs" / f"{s}_f{k}_l{leaves}_lr{lr}_s{sd}.json"
                p = params_for(leaves, lr, sd, a.min_leaf)
                n_trees = trees[(leaves, lr)]
                if path.exists():
                    r = json.loads(path.read_text())
                    assert r["params"] == p and r["best_iter"] == n_trees, f"{path} has other settings"
                    continue
                if out_of_time():
                    return
                if dtr is None:
                    dtr = dataset(*part(fold_q != k, s), s)
                    Xte, yte, gte = part(test_q, s)
                t = time.time()
                m = lgb.train(p, dtr, num_boost_round=n_trees)
                t_train = time.time() - t
                sc = m.predict(Xte)
                per_q = {f"ndcg@{c}": ndcg_per_query(yte, sc, gte, c) for c in (1, 5, 10)}
                gain = m.feature_importance("gain")
                r = dict(set=s, fold=k, leaves=leaves, lr=lr, seed=sd, params=p, max_trees=a.max_trees,
                         early_stop=a.early_stop, best_iter=n_trees, hit_cap=n_trees >= a.max_trees - a.early_stop,
                         vali_ndcg5=round(score[(leaves, lr)], 6),
                         **{f"test_{c}": round(float(np.nanmean(v)), 6) for c, v in per_q.items()},
                         n_fit_q=int((fold_q != k).sum()), n_vali_q=0, n_test_q=int(len(test_qids)),
                         train_s=round(t_train + sum(x["train_s"] for x in inner[(leaves, lr)]) * (sd == seeds[0]), 1),
                         test_qids=test_qids.tolist(),
                         per_query={c: [round(float(x), 6) for x in v] for c, v in per_q.items()},
                         gain=dict(zip(names[s], [round(float(g), 3) for g in gain])))
                path.write_text(json.dumps(r))
                print(f"  final {s} f{k} l{leaves} lr{lr} s{sd}: {n_trees} trees in {t_train:.0f}s | "
                      f"test NDCG@5 {r['test_ndcg@5']:.4f}", flush=True)
            dtr = Xte = None
    print(f"\nall done in {(time.time() - t0) / 60:.0f} min", flush=True)


if __name__ == "__main__":
    main()
