"""Phase 3: every number the report needs, written to results/final/.

    uv run python scripts/analyze.py                 # everything
    uv run python scripts/analyze.py --skip-latency  # while other jobs use the CPU

Reads the result JSONs and saved test scores (results/lgbm, results/dasalc,
results/kaggle_lgbm_istella_l*), rebuilds per-query NDCG from the test labels, and writes:
  main_table.{csv,md}  ours vs Qin et al. (2021) Table 3 / Table 8
  empty_rule.md        the main rows under the one / zero / skip rules for empty queries
  significance.md      paired t-tests on per-query NDCG@5, seed spread
  crossover.{csv,md}   dataset traits next to the LightGBM - DASALC gap
  per_query.{csv,md}   where each model wins: win rates and gaps by query type, a 50/50 blend
  train_size.{csv,png} NDCG@5 vs training fraction on WEB30K
  list_size.md         WEB30K DASALC trained on whole lists vs lists cut to 200 docs (session F)
  latency.md           CPU, single-thread scoring time on WEB30K
  facts.md             one line per number the report may use, with its source file
Model selection uses validation only: the LightGBM grid winner by vali NDCG@5, and the DASALC
config with the best mean vali NDCG@5 over its seeds. Test numbers never choose anything.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import re
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

from ltr.data import CACHE, DATASETS, RAW, RESULTS, _groups
from ltr.metrics import ndcg_per_query

FINAL = RESULTS / "final"
K = (1, 5, 10)
RULES = ("one", "zero", "skip")
ORDER = ["MSLR-WEB30K", "yahoo-set1", "istella", "istella-s", "MSLR-WEB10K", "MQ2007", "MQ2008"]
NAME = {"MSLR-WEB30K": "WEB30K", "yahoo-set1": "Yahoo", "istella": "Istella", "istella-s": "Istella-S",
        "MSLR-WEB10K": "WEB10K", "MQ2007": "MQ2007", "MQ2008": "MQ2008"}
# Qin et al. (ICLR 2021), Table 3 (NDCG@1/5/10). DASALC(0.0) on WEB30K is from Table 8.
PAPER = {
    "MSLR-WEB30K": {"λMART": (50.73, 49.66, 51.48), "DASALC": (50.95, 50.92, 52.88),
                    "DASALC-ens": (51.89, 51.72, 53.73), "DASALC σ=0": (50.19, 50.49, 52.47)},
    "yahoo-set1": {"λMART": (71.88, 74.21, 78.02), "DASALC": (70.98, 73.76, 77.66),
                   "DASALC-ens": (71.24, 74.07, 77.97)},
    "istella": {"λMART": (74.92, 71.24, 76.07), "DASALC": (72.77, 70.06, 75.30),
                "DASALC-ens": (74.40, 71.32, 76.44)},
}
# Qin et al. Table 1: queries (train, vali, test)
PAPER_SPLITS = {"MSLR-WEB30K": (18919, 6306, 6306), "yahoo-set1": (19944, 2994, 6983),
                "istella": (20901, 2318, 9799)}
FACTS: list[tuple[str, str, str]] = []  # (claim, value, source)


def fact(claim: str, value, source: str) -> None:
    FACTS.append((claim, str(value), source))


def pct(x: float) -> str:
    return f"{100 * x:.2f}"


def rel(p: Path) -> str:
    return str(p.relative_to(RESULTS.parent))


# ---------------------------------------------------------------- test labels
def test_labels(ds: str) -> tuple[np.ndarray, np.ndarray]:
    """Test-split labels and group sizes, without loading the features.
    From the .npz cache when it exists (npz members load one at a time), else by reading only
    the first two tokens of each line of the raw file (full Istella has no laptop cache)."""
    paths = DATASETS[ds][1]
    tag = f"{ds}_f1_test" if "{fold}" in paths["test"] else f"{ds}_test"
    cache = CACHE / f"{tag}.npz"
    if cache.exists():
        d = np.load(cache)
        return d["y"], d["group"]
    small = CACHE / f"{tag}_labels.npz"
    if small.exists():
        d = np.load(small)
        return d["y"], d["group"]
    path = RAW / paths["test"].format(fold=1)
    print(f"reading labels from {path} (no cache)", flush=True)
    ys, qs = [], []
    with (gzip.open(path, "rb") if path.suffix == ".gz" else open(path, "rb")) as f:
        for line in f:
            lab, q, _ = line.split(maxsplit=2)
            ys.append(float(lab))
            qs.append(int(q[4:]))  # "qid:123"
    y, qid = np.array(ys, np.float32), np.array(qs, np.int64)
    group = _groups(qid)
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(small, y=y, group=group)
    return y, group


# ---------------------------------------------------------------- runs
class Run:
    """One trained model: its JSON, and its test scores if saved."""

    def __init__(self, path: Path):
        self.path = path
        self.r = json.loads(path.read_text())
        npy = path.with_name(path.stem + "_test_scores.npy")
        self.scores = np.load(npy).astype(np.float64) if npy.exists() else None

    @property
    def tag(self) -> str:
        return self.r.get("tag") or self.r.get("args", {}).get("tag", "")

    def vali(self) -> float:
        if "best_vali_ndcg5" in self.r:  # DASALC
            return self.r["best_vali_ndcg5"]
        bt = self.r.get("by_trees")
        return bt[str(self.r["chosen_trees"])]["vali_ndcg5_skip"] if bt else float("nan")


def lgbm_winner(ds: str) -> Run | None:
    """Grid winner by vali NDCG@5 (skip). MQ2007/MQ2008: the original early-stopping setting."""
    dirs = [RESULTS / "lgbm"] + sorted(RESULTS.glob("kaggle_lgbm_*/results/lgbm"))
    grid = [Run(p) for d in dirs for p in d.glob(f"{ds}_f1_g_*.json")]
    if grid:
        return max(grid, key=Run.vali)
    es = RESULTS / "lgbm" / f"{ds}_f1_es_l31.json"
    return Run(es) if es.exists() else None


def lgbm_grid_size(ds: str) -> int:
    dirs = [RESULTS / "lgbm"] + sorted(RESULTS.glob("kaggle_lgbm_*/results/lgbm"))
    return sum(1 for d in dirs for _ in d.glob(f"{ds}_f1_g_*.json"))


def dasalc_configs(ds: str) -> dict[str, list[Run]]:
    """Final-protocol DASALC runs (tags _p_h*, _long_h*), grouped by config (tag minus _s<seed>)."""
    out = defaultdict(list)
    for p in sorted((RESULTS / "dasalc").glob(f"{ds}_f1_*.json")):
        tag = p.stem[len(f"{ds}_f1"):]
        if not re.match(r"_(p|long)_h\d+", tag) or "_full" in tag:  # _full: list-size experiment only
            continue
        out[re.sub(r"_s\d+$", "", tag)].append(Run(p))
    return out


def pick_dasalc(ds: str, noise0: bool) -> tuple[str, list[Run]] | None:
    """Config with the best mean vali NDCG@5, among those with the most seeds."""
    cands = {c: rs for c, rs in dasalc_configs(ds).items() if ("noise0" in c) == noise0}
    if not cands:
        return None
    most = max(len(rs) for rs in cands.values())
    cands = {c: rs for c, rs in cands.items() if len(rs) == most}
    c = max(cands, key=lambda c: np.mean([r.vali() for r in cands[c]]))
    return c, sorted(cands[c], key=lambda r: r.path.name)


# ---------------------------------------------------------------- per-query NDCG
class Data:
    def __init__(self, ds: str):
        self.ds = ds
        self.y, self.group = test_labels(ds)
        self.empty = np.array([self.y[s:s + n].max() == 0 for s, n in
                               zip(np.r_[0, np.cumsum(self.group)[:-1]], self.group)])
        self._pq = {}

    def pq(self, key: str, score: np.ndarray, k: int) -> np.ndarray:
        """Per-query NDCG@k (NaN for queries with no relevant doc), cached by key."""
        if (key, k) not in self._pq:
            assert len(score) == len(self.y), f"{key}: {len(score)} scores vs {len(self.y)} docs"
            self._pq[key, k] = ndcg_per_query(self.y, score, self.group, k)
        return self._pq[key, k]

    @staticmethod
    def mean(v: np.ndarray, rule: str) -> float:
        if rule == "skip":
            return float(np.nanmean(v))
        return float(np.mean(np.nan_to_num(v, nan=1.0 if rule == "one" else 0.0)))


def check_stored(d: Data, run: Run) -> None:
    """Our rebuilt NDCG must match the number the training script stored (rounded to 4 dp)."""
    for k in K:
        got = d.mean(d.pq(run.path.stem, run.scores, k), "skip")
        want = run.r[f"ndcg@{k}_skip"]
        assert abs(got - want) < 6e-5, f"{run.path.name}: ndcg@{k} {got:.5f} vs stored {want}"


def ens_scores(runs: list[Run]) -> np.ndarray:
    """DASALC-ens as in the paper: the average score of the seeds' models."""
    return np.mean([r.scores for r in runs], axis=0)


def zscore_per_query(score: np.ndarray, group: np.ndarray) -> np.ndarray:
    out = np.empty_like(score)
    s = 0
    for n in group:
        x = score[s:s + n]
        sd = x.std()
        out[s:s + n] = (x - x.mean()) / sd if sd > 0 else 0.0
        s += n
    return out


# ---------------------------------------------------------------- tables
def write_md(path: Path, title: str, header: list[str], rows: list[list], notes: str = "") -> None:
    lines = [f"# {title}", ""]
    if notes:
        lines += [notes.strip(), ""]
    lines += ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    path.write_text("\n".join(lines) + "\n")


def write_csv(path: Path, header: list[str], rows: list[list]) -> None:
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def main_and_rules(sel: dict) -> None:
    head = ["dataset", "model", "runs", "NDCG@1", "NDCG@5", "NDCG@10", "NDCG@5 seed std", "source"]
    rows, rule_rows = [], []
    for ds in ORDER:
        if ds not in sel:
            continue
        s, d = sel[ds], sel[ds]["data"]
        entries = []  # (label, list of per-run score vectors keys, source)
        if s["lgbm"] is not None and s["lgbm"].scores is not None:
            lg = s["lgbm"]
            entries.append(("λMART (ours)", [(lg.path.stem, lg.scores)], rel(lg.path)))
        for key, label in (("d15", "DASALC σ=1.5"), ("d0", "DASALC σ=0")):
            if s[key] is None:
                continue
            c, runs = s[key]
            src = f"results/dasalc/{ds}_f1{c}_s*.json"
            entries.append((f"{label} ({c.strip('_')})", [(r.path.stem, r.scores) for r in runs], src))
            if len(runs) > 1:
                entries.append((f"{label}-ens", [(f"ens{c}", ens_scores(runs))], src))
        for label, vecs, src in entries:
            by_k = {k: [d.mean(d.pq(key, sc, k), "skip") for key, sc in vecs] for k in K}
            sd5 = f"{100 * np.std(by_k[5], ddof=1):.2f}" if len(vecs) > 1 else ""
            rows.append([NAME[ds], label, len(vecs), *[pct(np.mean(by_k[k])) for k in K], sd5, src])
            r5 = {rule: np.mean([d.mean(d.pq(key, sc, 5), rule) for key, sc in vecs]) for rule in RULES}
            rule_rows.append([NAME[ds], label, *[pct(r5[r]) for r in RULES]])
            s.setdefault("ndcg5", {})[label] = float(np.mean(by_k[5]))
            fact(f"{NAME[ds]} {label} test NDCG@5 (skip, mean of {len(vecs)} run(s))",
                 pct(np.mean(by_k[5])) + (f" ± {sd5}" if sd5 else ""), src)
        for label, v in PAPER.get(ds, {}).items():
            rows.append([NAME[ds], f"paper: {label}", "", *[f"{x:.2f}" for x in v], "",
                         "Qin et al. 2021, Table 8" if "σ=0" in label else "Qin et al. 2021, Table 3"])
        if s["lgbm"] is not None and s["lgbm"].scores is None:  # no saved scores: JSON numbers only
            lg = s["lgbm"]
            rows.append([NAME[ds], "λMART (ours, untuned, no scores)", 1,
                         *[pct(lg.r[f"ndcg@{k}_skip"]) for k in K], "", rel(lg.path)])
    write_csv(FINAL / "main_table.csv", head, rows)
    write_md(FINAL / "main_table.md", "Main table: test NDCG@k (skip rule), ours vs the paper", head, rows,
             """
Ours: NDCG under the skip rule (queries with no relevant document left out). λMART = LightGBM
lambdarank, grid winner chosen on validation NDCG@5. DASALC rows: the config with the best mean
validation NDCG@5 over its seeds, for each noise level; the number is the mean over the seeds and
"-ens" averages the seeds' scores (the paper's DASALC-ens). Paper numbers are from TF-Ranking and
LightGBM's own NDCG, whose empty-query rules differ (see empty_rule.md).
""")

    # empty-query rule
    erows = []
    for ds in ORDER:
        if ds in sel:
            d = sel[ds]["data"]
            erows.append([NAME[ds], d.group.size, int(d.empty.sum()), f"{100 * d.empty.mean():.2f}%"])
            fact(f"{NAME[ds]} test queries with no relevant document", f"{d.empty.sum()} of {d.group.size} "
                 f"({100 * d.empty.mean():.2f}%)", "results/final/empty_rule.md")
    gap_rows = []
    for ds in ("MSLR-WEB30K", "yahoo-set1", "istella"):
        s = sel.get(ds)
        if not s or "λMART (ours)" not in s.get("ndcg5", {}):
            continue
        d, lg = s["data"], s["lgbm"]
        g = {r: 100 * d.mean(d.pq(lg.path.stem, lg.scores, 5), r) - PAPER[ds]["λMART"][1] for r in RULES}
        gap_rows.append([NAME[ds], *[f"{g[r]:+.2f}" for r in RULES]])
        for r in RULES:
            fact(f"{NAME[ds]} our λMART minus paper λMART, NDCG@5, rule {r}", f"{g[r]:+.2f}",
                 "results/final/empty_rule.md")
    lines = ["# Empty-query rule", "",
             "Queries with no relevant document have no ideal DCG. Rules: `one` scores them 1 "
             "(LightGBM's default), `zero` scores them 0 (TF-Ranking), `skip` leaves them out (this report).", "",
             "## Empty test queries", "", "| dataset | test queries | empty | share |", "|---|---|---|---|",
             *["| " + " | ".join(map(str, r)) + " |" for r in erows], "",
             "## Main rows, NDCG@5 under each rule", "", "| dataset | model | one | zero | skip |",
             "|---|---|---|---|---|", *["| " + " | ".join(map(str, r)) + " |" for r in rule_rows], "",
             "## Our λMART minus the paper's λMART (NDCG@5 points)", "",
             "Istella has almost no empty queries, so its gap barely depends on the rule; a rule that "
             "brings WEB30K's gap close to Istella's is the one consistent with the paper's numbers.", "",
             "| dataset | one | zero | skip |", "|---|---|---|---|",
             *["| " + " | ".join(map(str, r)) + " |" for r in gap_rows], ""]
    if len(gap_rows) == 3:
        ist = {r: float(gap_rows[2][1 + i]) for i, r in enumerate(RULES)}
        web = {r: float(gap_rows[0][1 + i]) for i, r in enumerate(RULES)}
        best = min(RULES, key=lambda r: abs(web[r] - ist[r]))
        lines.append(f"WEB30K's gap is closest to Istella's under `{best}` "
                     f"({web[best]:+.2f} vs {ist[best]:+.2f}).")
        fact("Rule under which WEB30K's λMART gap to the paper matches Istella's", best,
             "results/final/empty_rule.md")
    (FINAL / "empty_rule.md").write_text("\n".join(lines) + "\n")


def significance(sel: dict) -> None:
    rows = []
    for ds in ORDER:
        s = sel.get(ds)
        if not s or s["lgbm"] is None or s["lgbm"].scores is None:
            continue
        d, lg = s["data"], s["lgbm"]
        a = d.pq(lg.path.stem, lg.scores, 5)
        keep = ~np.isnan(a)
        for key, label in (("d15", "DASALC σ=1.5"), ("d0", "DASALC σ=0")):
            if s[key] is None:
                continue
            c, runs = s[key]
            ps, diffs = [], []
            for r in runs:
                b = d.pq(r.path.stem, r.scores, 5)
                ps.append(stats.ttest_rel(a[keep], b[keep]).pvalue)
                diffs.append(100 * (np.mean(a[keep]) - np.mean(b[keep])))
            e = d.pq(f"ens{c}", ens_scores(runs), 5) if len(runs) > 1 else None
            pe = stats.ttest_rel(a[keep], e[keep]).pvalue if e is not None else float("nan")
            de = 100 * (np.mean(a[keep]) - np.mean(e[keep])) if e is not None else float("nan")
            rows.append([NAME[ds], label, len(runs), keep.sum(), f"{np.mean(diffs):+.2f}", f"{max(ps):.1e}",
                         f"{de:+.2f}" if e is not None else "", f"{pe:.1e}" if e is not None else ""])
            fact(f"{NAME[ds]} λMART − {label}, NDCG@5 (mean over seeds); largest p over seeds",
                 f"{np.mean(diffs):+.2f}; p ≤ {max(ps):.1e}", "results/final/significance.md")
            if e is not None:
                fact(f"{NAME[ds]} λMART − {label}-ens, NDCG@5; p", f"{de:+.2f}; p = {pe:.1e}",
                     "results/final/significance.md")
    write_md(FINAL / "significance.md", "Significance: λMART vs DASALC, per-query NDCG@5",
             ["dataset", "DASALC", "seeds", "queries", "λMART − DASALC (mean over seeds)",
              "largest p over seeds", "λMART − ens", "p (ens)"], rows,
             """
Paired two-tailed t-test on per-query NDCG@5 over the test queries that have a relevant document
(skip rule). Each seed is tested on its own against λMART; the column shows the largest (least
significant) p-value of the seeds. Positive gaps mean λMART is better. Seed spread: see the
"NDCG@5 seed std" column of main_table.md.
""")


def crossover(sel: dict) -> None:
    rows = []
    for ds in ORDER:
        s = sel.get(ds)
        if not s:
            continue
        d = s["data"]
        lab, cnt = np.unique(d.y, return_counts=True)
        dist = " ".join(f"{int(l)}:{100 * c / cnt.sum():.0f}%" for l, c in zip(lab, cnt))
        relq = np.add.reduceat((d.y > 0).astype(np.int64), np.r_[0, np.cumsum(d.group)[:-1]])
        some = (s["d0"] or s["d15"])[1][0]
        n_tr = some.r.get("n_train_queries")
        n5 = s.get("ndcg5", {})
        lg = n5.get("λMART (ours)")
        best_key = max((k for k in n5 if k.startswith("DASALC") and not k.endswith("-ens")),
                       key=lambda k: n5[k], default=None)
        ens_key = best_key.split(" (")[0] + "-ens" if best_key else None
        gap = f"{100 * (lg - n5[best_key]):+.2f}" if lg and best_key else ""
        gap_e = f"{100 * (lg - n5[ens_key]):+.2f}" if lg and ens_key in n5 else ""
        rows.append([NAME[ds], DATASETS[ds][0], n_tr, d.group.size, f"{d.group.mean():.0f}",
                     f"{np.median(relq):.0f}", f"{100 * d.empty.mean():.1f}%", dist,
                     best_key.split(" (")[0] if best_key else "", gap, gap_e])
        if gap:
            fact(f"{NAME[ds]} gap λMART − best DASALC (NDCG@5 points)", gap, "results/final/crossover.md")
        if ds in PAPER_SPLITS:
            ptr, _, pte = PAPER_SPLITS[ds]
            fact(f"{NAME[ds]} train / test queries, ours vs paper Table 1",
                 f"{n_tr} / {d.group.size} vs {ptr} / {pte}", "results/final/crossover.md")
    head = ["dataset", "features", "train queries", "test queries", "docs/query (test)",
            "median relevant docs/query", "empty queries", "label distribution (test docs)",
            "best DASALC (test)", "λMART − DASALC", "λMART − DASALC-ens"]
    write_csv(FINAL / "crossover.csv", head, rows)
    write_md(FINAL / "crossover.md", "Crossover: dataset traits vs the λMART − DASALC gap (NDCG@5)", head, rows,
             """
Gap = our λMART minus DASALC (mean over seeds) at test NDCG@5, skip rule. "Best DASALC (test)"
names the noise level with the higher test mean here, so this column is descriptive only; the
main table's choice is by validation. A negative gap would mean DASALC wins.
""")


def per_query(sel: dict) -> None:
    """Where each model wins: per-query NDCG@5 of λMART vs the DASALC ensemble of the config
    chosen on validation (σ=0 or 1.5, whichever has the better mean vali)."""
    rows, sums = [], []
    for ds in ORDER:
        s = sel.get(ds)
        if not s or s["lgbm"] is None or s["lgbm"].scores is None:
            continue
        d, lg = s["data"], s["lgbm"]
        cands = [x for x in (s["d0"], s["d15"]) if x]
        c, runs = max(cands, key=lambda x: np.mean([r.vali() for r in x[1]]))
        ds_score = ens_scores(runs) if len(runs) > 1 else runs[0].scores
        dlabel = f"DASALC{c}" + ("-ens" if len(runs) > 1 else "")
        a = d.pq(lg.path.stem, lg.scores, 5)
        b = d.pq(f"ens{c}" if len(runs) > 1 else runs[0].path.stem, ds_score, 5)
        keep = ~np.isnan(a)
        a, b = a[keep], b[keep]
        delta = b - a  # > 0: DASALC better
        n = d.group[keep]
        starts = np.r_[0, np.cumsum(d.group)[:-1]][keep]
        nrel = np.array([(d.y[s0:s0 + m] > 0).sum() for s0, m in zip(starts, n)])
        maxlab = np.array([d.y[s0:s0 + m].max() for s0, m in zip(starts, n)])
        win, loss = np.mean(delta > 1e-9), np.mean(delta < -1e-9)
        # untuned 50/50 blend of the two models' per-query z-scored scores
        blend = zscore_per_query(lg.scores, d.group) + zscore_per_query(ds_score, d.group)
        bl = d.pq(f"blend{c}", blend, 5)[keep]
        p_bl = stats.ttest_rel(bl, a).pvalue
        oracle = np.maximum(a, b)
        sums.append([NAME[ds], dlabel, keep.sum(), f"{100 * win:.1f}%", f"{100 * (1 - win - loss):.1f}%",
                     f"{100 * loss:.1f}%", pct(a.mean()), pct(b.mean()), pct(bl.mean()),
                     f"{100 * (bl.mean() - a.mean()):+.2f}", f"{p_bl:.1e}", pct(oracle.mean())])
        fact(f"{NAME[ds]} share of test queries where {dlabel} beats λMART / ties / loses (NDCG@5)",
             f"{100 * win:.1f}% / {100 * (1 - win - loss):.1f}% / {100 * loss:.1f}%", "results/final/per_query.md")
        fact(f"{NAME[ds]} 50/50 blend of λMART and {dlabel}, NDCG@5; gain over λMART; p",
             f"{pct(bl.mean())}; {100 * (bl.mean() - a.mean()):+.2f}; p = {p_bl:.1e}", "results/final/per_query.md")

        def buckets(name, v, edges, labels):
            for lo, hi, lab in zip(edges[:-1], edges[1:], labels):
                m = (v >= lo) & (v < hi)
                if m.sum() < 20:
                    continue
                dm, se = delta[m].mean(), delta[m].std(ddof=1) / np.sqrt(m.sum())
                rows.append([NAME[ds], name, lab, int(m.sum()), pct(a[m].mean()), pct(b[m].mean()),
                             f"{100 * dm:+.2f}", f"±{100 * 1.96 * se:.2f}", f"{100 * np.mean(delta[m] > 1e-9):.1f}%",
                             f"{100 * np.mean(delta[m] < -1e-9):.1f}%"])

        q = np.unique(np.quantile(n, [0, .25, .5, .75, 1]))
        q[-1] += 1
        buckets("docs/query", n, q, [f"{int(lo)}–{int(hi) - 1}" for lo, hi in zip(q[:-1], q[1:])])
        r = np.unique(np.quantile(nrel, [0, .25, .5, .75, 1]))
        r[-1] += 1
        buckets("relevant docs", nrel, r, [f"{int(lo)}–{int(hi) - 1}" for lo, hi in zip(r[:-1], r[1:])])
        ml = np.unique(maxlab)
        buckets("max label", maxlab, np.r_[ml, ml[-1] + 1], [f"{int(x)}" for x in ml])
        # DASALC trains on lists sampled down to --list-size docs; longer lists are only seen whole at test
        cap = runs[0].r["args"]["list_size"]
        buckets("docs/query vs train list size", n, np.array([0, cap + 1, n.max() + 1]),
                [f"≤{cap}", f">{cap}"])
        # query difficulty, measured by both models (so neither model's own errors define the split)
        hq = np.array([0, .3, .6, .9, 1.01])
        buckets("mean NDCG@5 of both", (a + b) / 2, hq, ["<0.3", "0.3–0.6", "0.6–0.9", "≥0.9"])
    head = ["dataset", "DASALC", "queries", "DASALC wins", "ties", "λMART wins", "λMART", "DASALC",
            "50/50 blend", "blend − λMART", "p (blend vs λMART)", "per-query oracle"]
    write_csv(FINAL / "per_query_summary.csv", head, sums)
    bhead = ["dataset", "split by", "bucket", "queries", "λMART", "DASALC", "DASALC − λMART", "95% CI",
             "DASALC wins", "λMART wins"]
    write_csv(FINAL / "per_query.csv", bhead, rows)
    lines = ["# Where each model wins (per-query NDCG@5, skip rule)", "",
             "λMART = the LightGBM grid winner. DASALC = the seed ensemble of the config with the better "
             "validation NDCG@5. Blend = sum of the two models' scores after z-scoring each within the "
             "query: fixed 50/50, not tuned, so it uses no test information. Oracle = per query, the better "
             "of the two (an upper bound on what choosing between them could give, not a real model).", "",
             "| " + " | ".join(head) + " |", "|" + "---|" * len(head),
             *["| " + " | ".join(map(str, r)) + " |" for r in sums], "",
             "## By query type", "",
             "Buckets are quartiles of the test queries (merged when equal); buckets under 20 queries are "
             "dropped. Positive DASALC − λMART means DASALC is better there. \"docs/query vs train list "
             "size\": DASALC trains on lists randomly cut to that many docs, so longer test lists are never "
             "seen whole in training. \"Mean NDCG@5 of both\" splits by query difficulty as judged by both "
             "models together.", "",
             "| " + " | ".join(bhead) + " |", "|" + "---|" * len(bhead),
             *["| " + " | ".join(map(str, r)) + " |" for r in rows], ""]
    (FINAL / "per_query.md").write_text("\n".join(lines) + "\n")


def list_size(sel: dict, full="_long_h512_noise0_full", base="_long_h512_noise0") -> None:
    """WEB30K DASALC trained on whole lists vs on lists cut to 200 docs (otherwise identical)."""
    ds = "MSLR-WEB30K"
    d, lg = sel[ds]["data"], sel[ds]["lgbm"]
    def runs_of(cfg):
        return [Run(p) for p in sorted((RESULTS / "dasalc").glob(f"{ds}_f1{cfg}_s[0-9].json"))]
    F = runs_of(full)
    seeds = {r.r["args"]["seed"] for r in F}
    B = [r for r in runs_of(base) if r.r["args"]["seed"] in seeds]  # same seeds on both sides
    if not F:
        print("list-size experiment: no results yet", flush=True)
        return
    for r in F + B:
        check_stored(d, r)
    a = d.pq(lg.path.stem, lg.scores, 5)
    keep = ~np.isnan(a)
    n = d.group[keep]
    cap = B[0].r["args"]["list_size"]
    masks = {"all queries": np.ones(keep.sum(), bool), f"≤{cap} docs": n <= cap, f">{cap} docs": n > cap}
    rows = []
    for label, runs, key in ((f"lists cut to {cap}", B, "base"), ("whole lists", F, "full")):
        per_seed = [d.pq(r.path.stem, r.scores, 5)[keep] for r in runs]
        ens = d.pq(f"ens{key}", ens_scores(runs), 5)[keep]
        row = [label, len(runs), f"{np.mean([r.vali() for r in runs]) * 100:.2f}",
               ", ".join(r.r["stopped_by"] for r in runs)]
        for m in masks.values():
            row += [pct(np.mean([v[m].mean() for v in per_seed])), pct(ens[m].mean()),
                    f"{100 * (ens[m].mean() - a[keep][m].mean()):+.2f}"]
        rows.append(row)
        if key == "full":
            fe = ens
        else:
            be = ens
    head = ["DASALC σ=0 trained on", "seeds", "vali NDCG@5", "stopped by"]
    for m in masks:
        head += [f"{m}: mean", f"{m}: ens", f"{m}: ens − λMART"]
    tests = []
    for label, m in masks.items():
        pv = stats.ttest_rel(fe[m], be[m]).pvalue
        tests.append(f"| {label} | {int(m.sum())} | {100 * (fe[m].mean() - be[m].mean()):+.2f} | {pv:.1e} |")
        fact(f"WEB30K whole-list minus 200-cut DASALC σ=0 ensemble, NDCG@5, {label}; p",
             f"{100 * (fe[m].mean() - be[m].mean()):+.2f}; p = {pv:.1e}", "results/final/list_size.md")
    write_md(FINAL / "list_size.md", "List-size test: WEB30K DASALC σ=0 trained on whole lists", head, rows,
             f"""
Both rows use identical settings (`{base}` from session E vs `{full}` from session F) except the
training list size: {cap} documents sampled per query, or every document. Test NDCG@5, skip rule; "mean" is
over the seeds, "ens" averages the seeds' scores; λMART = the grid winner ({pct(a[keep].mean())}).
Validation NDCG@5 is the mean over seeds.
""")
    with open(FINAL / "list_size.md", "a") as f:
        f.write("\n## Whole lists minus cut lists (ensembles, paired t-test per query)\n\n"
                "| queries | n | difference | p |\n|---|---|---|---|\n" + "\n".join(tests) + "\n")


def train_size(sel: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ds = "MSLR-WEB30K"
    d = sel[ds]["data"]
    lg_full = sel[ds]["lgbm"]
    pts = []  # (model, frac, n_train, ndcg5, source)
    for frac in (0.1, 0.3):
        p = RESULTS / "lgbm" / f"{ds}_f1_frac{frac}_s0.json"
        if p.exists():
            r = Run(p)
            pts.append(("λMART", frac, r.r["n_train_queries"], d.mean(d.pq(p.stem, r.scores, 5), "skip"), rel(p)))
    pts.append(("λMART", 1.0, lg_full.r["n_train_queries"],
                d.mean(d.pq(lg_full.path.stem, lg_full.scores, 5), "skip"), rel(lg_full.path)))
    # DASALC at 10%/30% used the session-A noise-0 config (40 epochs); 100% is the same config, seed 0.
    for frac, p in ((0.1, f"{ds}_f1_p_best_frac0.1_s0.json"), (0.3, f"{ds}_f1_p_best_frac0.3_s0.json"),
                    (1.0, f"{ds}_f1_p_h512_noise0_s0.json")):
        p = RESULTS / "dasalc" / p
        if p.exists():
            r = Run(p)
            pts.append(("DASALC σ=0", frac, r.r["n_train_queries"],
                        d.mean(d.pq(p.stem, r.scores, 5), "skip"), rel(p)))
    rows = [[m, f, n, pct(v), src] for m, f, n, v, src in pts]
    write_csv(FINAL / "train_size.csv", ["model", "train fraction", "train queries", "NDCG@5", "source"], rows)
    for m, f, n, v, src in pts:
        fact(f"WEB30K {m} trained on {int(100 * f)}% of the queries ({n}), test NDCG@5", pct(v), src)
    fig, ax = plt.subplots(figsize=(4.5, 3.2))
    for m, mk in (("λMART", "o"), ("DASALC σ=0", "s")):
        xs = [n for mm, _, n, _, _ in pts if mm == m]
        ys = [100 * v for mm, _, _, v, _ in pts if mm == m]
        ax.plot(xs, ys, marker=mk, label=m)
    ax.set_xscale("log")
    xs = sorted({n for _, _, n, _, _ in pts})
    ax.set_xticks(xs, [f"{n:,}\n({int(100 * f)}%)" for n, f in
                       sorted({(n, f) for _, f, n, _, _ in pts})])
    ax.minorticks_off()
    ax.set_xlabel("training queries (WEB30K, log scale)")
    ax.set_ylabel("test NDCG@5")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FINAL / "train_size.png", dpi=200)


def time_model(kind: str, path: Path) -> dict:
    """Score every WEB30K test query on the CPU, one thread, one query at a time.
    Runs in its own process (see latency): torch and LightGBM bring two OpenMP runtimes on macOS."""
    from ltr.data import load_split
    from ltr.metrics import mean_ndcg

    te = load_split("MSLR-WEB30K", "test")
    starts = np.r_[0, np.cumsum(te.group)[:-1]]
    r = json.loads(path.read_text())
    if kind.startswith("lgbm"):  # "lgbm" (all chosen trees) or "lgbm<k>" (the first k trees)
        import lightgbm as lgb
        booster = lgb.Booster(model_file=str(path.with_name(path.stem + ".lgb.txt")), params={"num_threads": 1})
        k = int(kind[4:] or r["chosen_trees"])
        t0 = time.perf_counter()
        s = np.concatenate([booster.predict(te.X[a:a + n], num_iteration=k, num_threads=1)
                            for a, n in zip(starts, te.group)])
        sec, size = time.perf_counter() - t0, f"{k} trees, {r['args']['leaves']} leaves"
        if k != r["chosen_trees"]:
            r = dict(r, **{"ndcg@5_skip": r["by_trees"][str(k)]["ndcg@5_skip"]})
    else:
        import torch
        from ltr.dasalc import DASALC, log1p_transform
        torch.set_num_threads(1)
        a = r["args"]
        model = DASALC(te.X.shape[1], hidden=a["hidden"], layers=a["layers"], noise_std=a["noise"],
                       use_attn=not a["no_attn"], attn_layers=a["attn_layers"], heads=a["heads"],
                       head_size=a["head_size"], dropout=a["dropout"], out_dropout=a["out_dropout"])
        model.load_state_dict(torch.load(path.with_name(path.stem + ".pt"), map_location="cpu"))
        model.eval()
        out = []
        with torch.no_grad():
            t0 = time.perf_counter()
            for b, n in zip(starts, te.group):
                x = torch.from_numpy(log1p_transform(te.X[b:b + n], r["log1p"]))[None]
                out.append(model(x, torch.ones(1, n, dtype=torch.bool))[0].numpy())
            sec = time.perf_counter() - t0
        s = np.concatenate(out)
        size = f"{sum(p.numel() for p in model.parameters()) / 1e6:.2f} M parameters"
    got = mean_ndcg(te.y, s, te.group, 5, "skip")
    return dict(ms_per_query=1000 * sec / te.n_queries, size=size, ndcg5=got, stored=r["ndcg@5_skip"],
                n_queries=te.n_queries, docs_per_query=float(te.group.mean()))


def latency(sel: dict) -> None:
    import subprocess
    import sys

    ds = "MSLR-WEB30K"
    lg = sel[ds]["lgbm"]
    c, runs = sel[ds]["d0"]
    res = {}
    for kind, path in (("lgbm", lg.path), ("lgbm300", lg.path), ("dasalc", runs[0].path)):
        out = subprocess.run([sys.executable, __file__, "--time-model", kind, str(path)],
                             capture_output=True, text=True, check=True)
        res[kind] = json.loads(out.stdout.strip().splitlines()[-1])
        # CPU vs GPU float differences can flip near-ties, so DASALC gets a looser tolerance
        tol = 2e-4 if kind == "dasalc" else 6e-5
        assert abs(res[kind]["ndcg5"] - res[kind]["stored"]) < tol, (kind, res[kind])
    L, L3, D = res["lgbm"], res["lgbm300"], res["dasalc"]
    mf = rel(lg.path.with_name(lg.path.stem + ".lgb.txt"))
    rows = [["λMART (chosen)", L["size"], f"{L['ms_per_query']:.2f}", pct(L["ndcg5"]), mf],
            ["λMART, first 300 trees", L3["size"], f"{L3['ms_per_query']:.2f}", pct(L3["ndcg5"]), mf],
            [f"DASALC{c} (seed 0)", D["size"], f"{D['ms_per_query']:.2f}", pct(D["ndcg5"]),
             rel(runs[0].path.with_name(runs[0].path.stem + ".pt"))]]
    write_md(FINAL / "latency.md", "Latency: scoring WEB30K test queries on the laptop CPU",
             ["model", "size", "ms per query", "test NDCG@5", "model file"], rows,
             f"""
Apple M4 laptop, CPU only, one thread, one query at a time ({L['n_queries']} test queries, mean
{L['docs_per_query']:.0f} docs per query); DASALC time includes the log1p transform. Same machine, run
back to back, each model in its own process. Each model's scores were checked against its stored test
NDCG@5 (λMART {100 * L['ndcg5']:.2f}, DASALC {100 * D['ndcg5']:.2f}) before the timing was accepted.
""")
    fact("WEB30K λMART CPU latency, ms per query (1 thread)", f"{L['ms_per_query']:.2f}", "results/final/latency.md")
    fact(f"WEB30K DASALC{c} CPU latency, ms per query (1 thread)", f"{D['ms_per_query']:.2f}",
         "results/final/latency.md")
    fact("WEB30K λMART latency / DASALC latency", f"{L['ms_per_query'] / D['ms_per_query']:.1f}x",
         "results/final/latency.md")
    fact("WEB30K λMART cut to 300 trees: ms per query; test NDCG@5", f"{L3['ms_per_query']:.2f}; {pct(L3['ndcg5'])}",
         "results/final/latency.md")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-latency", action="store_true")
    ap.add_argument("--time-model", nargs=2, metavar=("KIND", "JSON"), help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.time_model:  # worker for latency()
        print(json.dumps(time_model(a.time_model[0], Path(a.time_model[1]))))
        return
    FINAL.mkdir(parents=True, exist_ok=True)
    sel = {}
    for ds in ORDER:
        lg, d0, d15 = lgbm_winner(ds), pick_dasalc(ds, True), pick_dasalc(ds, False)
        if lg is None and d0 is None and d15 is None:
            continue
        d = Data(ds)
        for run in ([lg] if lg is not None else []) + [r for x in (d0, d15) if x for r in x[1]]:
            if run.scores is not None:
                check_stored(d, run)
        sel[ds] = dict(data=d, lgbm=lg, d0=d0, d15=d15)
        msg = f"{NAME[ds]}: λMART {lg.path.name if lg else '-'}"
        if lg is not None:
            n = lgbm_grid_size(ds)
            msg += f" (grid of {n})" if n else ""
            fact(f"{NAME[ds]} λMART config chosen on vali", f"{lg.tag.strip('_')}, {lg.r.get('chosen_trees')} trees, "
                 f"vali NDCG@5 {pct(lg.vali())}", rel(lg.path))
        for name, x in (("σ=0", d0), ("σ=1.5", d15)):
            if x:
                msg += f"; DASALC {name} {x[0]} x{len(x[1])}"
                fact(f"{NAME[ds]} DASALC {name} config chosen on vali", f"{x[0].strip('_')}, mean vali NDCG@5 "
                     f"{pct(np.mean([r.vali() for r in x[1]]))} over {len(x[1])} seed(s)",
                     f"results/dasalc/{ds}_f1{x[0]}_s*.json")
        print(msg, flush=True)
    main_and_rules(sel)
    significance(sel)
    crossover(sel)
    per_query(sel)
    train_size(sel)
    list_size(sel)
    if not a.skip_latency:
        latency(sel)
    lines = ["# Facts sheet", "", "Every number the report may use, with the file it comes from. "
             "Written by `scripts/analyze.py`; do not edit by hand.", "",
             "| claim | value | source |", "|---|---|---|",
             *[f"| {c} | {v} | `{s}` |" for c, v, s in FACTS]]
    (FINAL / "facts.md").write_text("\n".join(lines) + "\n")
    print(f"wrote {len(list(FINAL.iterdir()))} files to {FINAL}", flush=True)


if __name__ == "__main__":
    main()
