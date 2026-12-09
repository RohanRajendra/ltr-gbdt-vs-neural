"""Summary of the Istella22 ColBERT-feature CV runs (scripts/istella22_colbert_cv.py).

Reads <dir>/runs/*.json and <dir>/chosen/*.json; writes <dir>/summary.md and <dir>/summary.csv.

For each feature set and fold, the config chosen on inner validation is retrained with every seed.
Per query, NDCG is averaged over seeds; fold means and the pooled mean over all test queries are
then computed from that. Significance compares feature sets on the same queries:
  per query (n = 2,198): paired two-tailed t-test, Wilcoxon signed-rank, paired bootstrap 95% CI
  per fold  (n = 5):     paired two-tailed t-test (the spec's test; little power with 5 pairs)

  PYENV_VERSION=3.11.15 uv run python scripts/istella22_colbert_report.py
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

from ltr.data import RESULTS, load_split
from ltr.metrics import ndcg_per_query

ROOT = Path(__file__).resolve().parents[1]
SETS = {"base": "220 Istella22 features", "colbert": "5 ColBERT features", "both": "all 225"}
KS = (1, 5, 10)
COLBERT_COLS = ["maxsim", "mean_max", "max_max", "coverage", "doc_empty"]


def pct(x):
    return 100 * x


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", type=Path, default=RESULTS / "istella22_colbert")
    ap.add_argument("--features", type=Path, default=ROOT / "dist/istella22_colbert/istella22_colbert_features.npy")
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--machine", default="a shared laptop", help="where the runs were trained, for the runtime note")
    a = ap.parse_args()

    runs = [json.loads(p.read_text()) for p in sorted((a.dir / "runs").glob("*.json"))]
    chosen = {(c["set"], c["fold"]): c for c in map(lambda p: json.loads(p.read_text()),
                                                    sorted((a.dir / "chosen").glob("*.json")))}
    folds = sorted({r["fold"] for r in runs})
    sets = [s for s in SETS if any(r["set"] == s for r in runs)]
    for s in sets:
        missing = [k for k in folds if (s, k) not in chosen]
        assert not missing, f"{s}: no chosen config for folds {missing}"
    seeds = sorted({r["seed"] for r in runs})

    # ---- per-query NDCG (seed-averaged) for the chosen config of each (set, fold)
    perq = {s: {c: {} for c in KS} for s in sets}   # set -> k -> qid -> ndcg
    fold_mean = defaultdict(dict)                    # (set, k) -> fold -> mean
    seed_std5 = defaultdict(list)                    # set -> per-fold std over seeds of NDCG@5
    sel_rows = []
    trees, train_s = defaultdict(list), defaultdict(float)
    inner = [json.loads(p.read_text()) for p in sorted((a.dir / "inner").glob("*.json"))] if (a.dir / "inner").exists() else []
    inner_s = defaultdict(float)
    for r in inner:
        inner_s[(r["set"], r["fold"], r["leaves"], r["lr"])] += r["train_s"]
        train_s[r["set"]] += r["train_s"]
    first_seed = min(r["seed"] for r in runs)
    for r in runs:  # nested: the seed-0 final's train_s includes that config's inner runs; count them once
        train_s[r["set"]] += r["train_s"] - (inner_s[(r["set"], r["fold"], r["leaves"], r["lr"])]
                                             if inner and r["seed"] == first_seed else 0)
    for s in sets:
        for k in folds:
            c = chosen[(s, k)]
            rs = [r for r in runs if r["set"] == s and r["fold"] == k and r["leaves"] == c["leaves"]
                  and r["lr"] == c["lr"]]
            got = sorted(r["seed"] for r in rs)
            assert got == seeds, f"{s} fold {k}: seeds {got}, expected {seeds}"
            qids = rs[0]["test_qids"]
            for kk in KS:
                M = np.array([r["per_query"][f"ndcg@{kk}"] for r in rs])  # seeds x queries
                for q, v in zip(qids, M.mean(0)):
                    perq[s][kk][q] = v
                fold_mean[(s, kk)][k] = float(np.nanmean(M.mean(0)))
                if kk == 5:
                    seed_std5[s].append(float(np.std(np.nanmean(M, 1), ddof=1)) if len(rs) > 1 else 0.0)
            trees[s] += [r["best_iter"] for r in rs]
            sel_rows.append((s, k, c["leaves"], c["lr"], c["vali_ndcg5"]))

    all_q = sorted(perq[sets[0]][5])
    for s in sets:
        assert sorted(perq[s][5]) == all_q, f"{s} covers different queries"

    # ---- reference: ColBERT maxsim alone, no training
    te = load_split("istella22", "test")
    F = np.load(a.features)
    starts = np.r_[0, np.cumsum(te.group)[:-1]]
    q_order = te.qid[starts].tolist()
    ref = {}
    for kk in KS:
        v = ndcg_per_query(te.y, np.nan_to_num(F[:, 0], nan=-1e9), te.group, kk)
        ref[kk] = dict(zip(q_order, v))
    fold_of = {}
    for s in sets[:1]:
        for k in folds:
            r = next(r for r in runs if r["set"] == s and r["fold"] == k)
            for q in r["test_qids"]:
                fold_of[q] = k

    def vec(d):
        return np.array([d[q] for q in all_q])

    if (a.dir / "inner").exists():
        protocol = ("Nested CV: for each test fold, every (leaves, lr) is trained on 3 of the 4 training folds "
                    "with early stopping on the 4th, in all 4 rotations; the config with the best mean "
                    "validation NDCG@5 is refit on all 4 training folds with the mean early-stopping tree count.")
    else:
        protocol = ("For each test fold, the (leaves, lr) is chosen on a seeded 10% inner validation split of "
                    "the training folds (also used for early stopping).")
    # ---- main table
    lines = ["# Istella22: LambdaMART with ColBERTv2 features (5-fold CV on the test queries)", ""]
    n_q = len(all_q)
    lines += [f"{n_q:,} test queries (all have a relevant doc), official folds "
              f"{[sum(1 for q in all_q if fold_of[q] == k) for k in folds]}. LightGBM lambdarank. " + protocol +
              f" Seeds {seeds}; NDCG is averaged over seeds per query.", "",
              "| features | NDCG@1 | NDCG@5 | NDCG@10 | NDCG@5 seed std | pooled NDCG@5 | trees (median) |",
              "|---|---|---|---|---|---|---|"]
    csv_rows = []
    for s in sets:
        cells = []
        row = {"features": s}
        for kk in KS:
            fm = np.array([fold_mean[(s, kk)][k] for k in folds])
            cells.append(f"{pct(fm.mean()):.2f} ± {pct(fm.std(ddof=1)):.2f}")
            row[f"ndcg@{kk}_mean"], row[f"ndcg@{kk}_std"] = round(pct(fm.mean()), 3), round(pct(fm.std(ddof=1)), 3)
            row[f"ndcg@{kk}_pooled"] = round(pct(np.nanmean(vec(perq[s][kk]))), 3)
        lines.append(f"| {s} ({SETS[s]}) | " + " | ".join(cells) +
                     f" | {pct(np.mean(seed_std5[s])):.2f} | {row['ndcg@5_pooled']:.2f} | {int(np.median(trees[s]))} |")
        csv_rows.append(row)
    cells = []
    for kk in KS:
        fm = np.array([np.nanmean([ref[kk][q] for q in all_q if fold_of[q] == k]) for k in folds])
        cells.append(f"{pct(fm.mean()):.2f} ± {pct(fm.std(ddof=1)):.2f}")
    lines.append(f"| reference: ColBERT maxsim alone, no training | " + " | ".join(cells) +
                 f" |  | {pct(np.nanmean(vec(ref[5]))):.2f} |  |")
    lines += ["", "Mean ± std over the 5 folds. Seed std: std over seeds of a fold's NDCG@5, averaged over folds. "
              "Pooled: mean over all queries (each is tested in exactly one fold).", ""]

    # ---- significance
    rng = np.random.default_rng(0)
    lines += ["## Significance", "",
              "| comparison | metric | mean gain | 95% CI (bootstrap) | t-test p (queries) | Wilcoxon p | "
              "better / worse / tied queries | t-test p (5 folds) |", "|---|---|---|---|---|---|---|---|"]
    pairs = [(x, y) for x, y in (("both", "base"), ("both", "colbert"), ("base", "colbert")) if x in sets and y in sets]
    for x, y in pairs:
        for kk in (5, 10):
            d = vec(perq[x][kk]) - vec(perq[y][kk])
            idx = rng.integers(0, len(d), (a.n_boot, len(d)))
            boot = d[idx].mean(1)
            lo, hi = np.percentile(boot, [2.5, 97.5])
            t_p = stats.ttest_rel(vec(perq[x][kk]), vec(perq[y][kk])).pvalue
            nz = d[np.abs(d) > 1e-12]
            w_p = stats.wilcoxon(nz).pvalue if len(nz) else 1.0
            fx = [fold_mean[(x, kk)][k] for k in folds]
            fy = [fold_mean[(y, kk)][k] for k in folds]
            f_p = stats.ttest_rel(fx, fy).pvalue
            lines.append(f"| {x} − {y} | NDCG@{kk} | {pct(d.mean()):+.2f} | [{pct(lo):+.2f}, {pct(hi):+.2f}] | "
                         f"{t_p:.1e} | {w_p:.1e} | {(d > 1e-12).sum()} / {(d < -1e-12).sum()} / "
                         f"{(np.abs(d) <= 1e-12).sum()} | {f_p:.3f} |")
    lines += ["", "Gains in NDCG points. Per-query tests use the seed-averaged NDCG of each query.", ""]

    # ---- per-fold detail
    lines += ["## Per fold (NDCG@5, seed-averaged) and chosen config", "",
              "| fold | " + " | ".join(sets) + " | " + " | ".join(f"{s} config" for s in sets) + " |",
              "|---|" + "---|" * (2 * len(sets))]
    for k in folds:
        lines.append(f"| {k} | " + " | ".join(f"{pct(fold_mean[(s, 5)][k]):.2f}" for s in sets) + " | " +
                     " | ".join(f"l{chosen[(s, k)]['leaves']} lr{chosen[(s, k)]['lr']}" for s in sets) + " |")
    lines.append("")

    # ---- grid sensitivity (seed 0)
    lines += ["## Every grid config (seed 0), mean over folds", "",
              "Test NDCG@5 of every config, to show how much the inner-validation choice matters. "
              "Only the chosen configs enter the tables above.", "",
              "| features | leaves | lr | vali NDCG@5 | test NDCG@5 | trees (median) | hit tree cap | chosen in folds |",
              "|---|---|---|---|---|---|---|---|"]
    for s in sets:
        cfgs = sorted({(r["leaves"], r["lr"]) for r in runs if r["set"] == s and r["seed"] == seeds[0]})
        for l, lr in cfgs:
            rs = [r for r in runs if r["set"] == s and r["seed"] == seeds[0] and r["leaves"] == l and r["lr"] == lr]
            if len(rs) < len(folds):
                continue
            ch = [k for k in folds if (chosen[(s, k)]["leaves"], chosen[(s, k)]["lr"]) == (l, lr)]
            lines.append(f"| {s} | {l} | {lr} | {pct(np.mean([r['vali_ndcg5'] for r in rs])):.2f} | "
                         f"{pct(np.mean([r['test_ndcg@5'] for r in rs])):.2f} | "
                         f"{int(np.median([r['best_iter'] for r in rs]))} | {sum(r['hit_cap'] for r in rs)} | "
                         f"{','.join(map(str, ch)) or '-'} |")
    if lines[-1].startswith("|---"):
        lines.append("| (no config has a seed-0 test run in every fold: final models were fit only for the chosen "
                     "configs) |  |  |  |  |  |  |  |")
    lines.append("")
    if inner:
        lines += ["## Inner-validation NDCG@5 of every config (nested CV), mean over test folds", "",
                  "Each test fold's score is the mean over its 4 inner validation folds; this is what the choice "
                  "was based on.", "", "| features | leaves | lr | inner NDCG@5 | trees (median) | chosen in folds |",
                  "|---|---|---|---|---|---|"]
        for s in sets:
            for l, lr in sorted({(r["leaves"], r["lr"]) for r in inner if r["set"] == s}):
                per_fold = [np.mean([r["vali_ndcg5"] for r in inner if r["set"] == s and r["fold"] == k
                                     and r["leaves"] == l and r["lr"] == lr]) for k in folds]
                ch = [k for k in folds if (chosen[(s, k)]["leaves"], chosen[(s, k)]["lr"]) == (l, lr)]
                tr = [r["best_iter"] for r in inner if r["set"] == s and r["leaves"] == l and r["lr"] == lr]
                lines.append(f"| {s} | {l} | {lr} | {pct(np.mean(per_fold)):.2f} | {int(np.median(tr))} | "
                             f"{','.join(map(str, ch)) or '-'} |")
        lines.append("")

    # ---- feature importance in the combined model
    if "both" in sets:
        G = []
        for k in folds:
            c = chosen[("both", k)]
            for r in runs:
                if r["set"] == "both" and r["fold"] == k and r["leaves"] == c["leaves"] and r["lr"] == c["lr"]:
                    g = np.array(list(r["gain"].values()))
                    G.append(g / g.sum())
                    names = list(r["gain"].keys())
        G = np.array(G).mean(0)
        order = np.argsort(-G)
        rank = {names[i]: j + 1 for j, i in enumerate(order)}
        lines += ["## Feature importance in the combined model (share of total split gain)", "",
                  f"ColBERT features together: {pct(G[[names.index(c) for c in COLBERT_COLS]].sum()):.1f}% of the gain "
                  f"(5 of 225 features). Averaged over folds and seeds of the chosen configs.", "",
                  "| feature | gain share | rank of 225 |", "|---|---|---|"]
        for c in COLBERT_COLS:
            lines.append(f"| {c} | {pct(G[names.index(c)]):.2f}% | {rank[c]} |")
        lines += ["", "Top 10 features overall: " +
                  ", ".join(f"{names[i]} ({pct(G[i]):.1f}%)" for i in order[:10]), ""]

    # ---- runtime
    lines += ["## Runtime", "", "Total LightGBM training time, all runs (inner validation runs included): " +
              ", ".join(f"{s} {train_s[s] / 60:.0f} min" for s in sets) +
              f" ({len(inner) + len(runs)} runs). Wall-clock time on {a.machine}; not a controlled benchmark.", ""]

    (a.dir / "summary.md").write_text("\n".join(lines))
    with open(a.dir / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0]))
        w.writeheader()
        w.writerows(csv_rows)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
