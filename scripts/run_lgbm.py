"""LightGBM lambdarank (LambdaMART) baseline on one dataset/fold.

Examples:
    uv run python scripts/run_lgbm.py MQ2008 --fold 1 --leaves 31
        early stopping on vali (the original behaviour)
    uv run python scripts/run_lgbm.py MSLR-WEB30K --leaves 500 --lr 0.1 \
        --max-trees 1000 --eval-trees 300,500,1000 --save-scores --tag _l500_lr0.1
        no early stopping: train 1000 trees once, score vali/test at each count in
        --eval-trees and pick `chosen_trees` by vali NDCG@5
Writes results/lgbm/<dataset>_f<fold><tag>.json, and with --save-scores / --save-model
<same stem>_test_scores.npy (float32, test-file order) and <same stem>.lgb.txt.
"""
from __future__ import annotations

import argparse
import json
import time

import lightgbm as lgb
import numpy as np

from ltr.data import RESULTS, head_queries, load_split, sample_queries
from ltr.metrics import mean_ndcg

p = argparse.ArgumentParser()
p.add_argument("dataset")
p.add_argument("--fold", type=int, default=1)
p.add_argument("--leaves", type=int, default=255)
p.add_argument("--lr", type=float, default=0.05)
p.add_argument("--min-leaf", type=int, default=50)
p.add_argument("--rounds", type=int, default=2000, help="cap when early stopping")
p.add_argument("--early-stop", type=int, default=100)
p.add_argument("--max-trees", type=int, default=None,
               help="train exactly this many trees, no early stopping")
p.add_argument("--eval-trees", default=None,
               help="comma list of tree counts to score (default: --max-trees only)")
p.add_argument("--save-scores", action="store_true")
p.add_argument("--save-model", action="store_true")
p.add_argument("--train-frac", type=float, default=1.0, help="seeded fraction of train queries")
p.add_argument("--frac-seed", type=int, default=0)
p.add_argument("--max-queries", type=int, default=None, help="smoke tests: first N queries per split")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--tag", default="", help="suffix for the results file name")
a = p.parse_args()

print(f"loading {a.dataset} (first load parses the text files: ~5 min for WEB30K, "
      "~30 min for full Istella; then it uses the .npz cache)", flush=True)
t0 = time.time()
tr, va, te = (load_split(a.dataset, s, a.fold) for s in ("train", "vali", "test"))
if a.max_queries:
    tr, va, te = (head_queries(s, a.max_queries) for s in (tr, va, te))
n_train_full = tr.n_queries
if a.train_frac < 1:
    tr = sample_queries(tr, a.train_frac, a.frac_seed)
t_load = time.time() - t0
print(f"{a.dataset} fold {a.fold}: train {tr.n_queries} q / {len(tr.y)} docs, "
      f"vali {va.n_queries} q, test {te.n_queries} q, {tr.X.shape[1]} feats  (load {t_load:.0f}s)",
      flush=True)

params = dict(objective="lambdarank", metric="ndcg", eval_at=[5, 10],
              learning_rate=a.lr, num_leaves=a.leaves, min_data_in_leaf=a.min_leaf,
              feature_fraction=0.9, bagging_fraction=0.9, bagging_freq=1,
              lambdarank_truncation_level=20, seed=a.seed, verbose=-1, num_threads=0)
dtr = lgb.Dataset(tr.X, tr.y, group=tr.group)


def progress(t_start, every=100):
    def cb(env):
        if (env.iteration + 1) % every == 0:
            print(f"[{env.iteration + 1}] {time.time() - t_start:.0f}s", flush=True)
    return cb


def ndcgs(split, score):
    return {f"ndcg@{k}_{e}": round(mean_ndcg(split.y, score, split.group, k, e), 4)
            for k in (1, 5, 10) for e in ("one", "zero", "skip")}


t0 = time.time()
if a.max_trees is None:  # original behaviour: early stopping on vali
    dva = lgb.Dataset(va.X, va.y, group=va.group, reference=dtr)
    model = lgb.train(params, dtr, num_boost_round=a.rounds, valid_sets=[dva], valid_names=["vali"],
                      callbacks=[lgb.early_stopping(a.early_stop, first_metric_only=True, verbose=False),
                                 lgb.log_evaluation(100)])
    chosen, by_trees = model.best_iteration, None
else:  # no early stopping and no per-round vali metric: score vali/test afterwards
    model = lgb.train(params, dtr, num_boost_round=a.max_trees, callbacks=[progress(t0)])
    counts = sorted({int(k) for k in (a.eval_trees or str(a.max_trees)).split(",")
                     if int(k) <= a.max_trees})
    by_trees = {}
    for k in counts:
        v = mean_ndcg(va.y, model.predict(va.X, num_iteration=k), va.group, 5, "skip")
        by_trees[k] = dict(vali_ndcg5_skip=round(v, 4),
                           **ndcgs(te, model.predict(te.X, num_iteration=k)))
        print(f"trees {k}: vali ndcg@5 {v:.4f}  test ndcg@5 {by_trees[k]['ndcg@5_skip']:.4f}",
              flush=True)
    # The empty-query rule only shifts every model by a constant, so the argmax is the same.
    chosen = max(counts, key=lambda k: by_trees[k]["vali_ndcg5_skip"])
t_train = time.time() - t0

t0 = time.time()
score = model.predict(te.X, num_iteration=chosen)
t_pred = time.time() - t0

res = dict(dataset=a.dataset, fold=a.fold, tag=a.tag, params=params, args=vars(a),
           best_iter=chosen, chosen_trees=chosen, by_trees=by_trees,
           n_train_queries=tr.n_queries, n_train_queries_full=n_train_full,
           load_sec=round(t_load, 1), train_sec=round(t_train, 1),
           predict_ms_per_query=round(1000 * t_pred / te.n_queries, 4),
           n_test_queries=te.n_queries, frac_test_queries_no_rel=float(np.mean(
               [te.y[s:s + n].max() == 0 for s, n in zip(np.cumsum(np.r_[0, te.group[:-1]]), te.group)])))
res.update(ndcgs(te, score))

out = RESULTS / "lgbm" / f"{a.dataset}_f{a.fold}{a.tag}.json"
out.parent.mkdir(parents=True, exist_ok=True)
if a.save_scores:
    np.save(out.with_name(out.stem + "_test_scores.npy"), score.astype(np.float32))
if a.save_model:
    model.save_model(str(out.with_name(out.stem + ".lgb.txt")), num_iteration=chosen)
out.write_text(json.dumps(res, indent=2))  # last, so its presence means the run finished
print(json.dumps({k: v for k, v in res.items() if k not in ("params", "args", "by_trees")}, indent=2))
