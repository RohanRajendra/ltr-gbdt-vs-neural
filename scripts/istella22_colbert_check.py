"""Head-to-head ColBERT check on Istella22 (Italian): same queries, same candidates, separate outputs.

Three steps, all writing under --out (default dist/istella22_colbert_check/):

  build    pick N seeded test queries that have >=1 relevant doc; for each, keep all relevant docs
           (cap --max-pos), the --n-hard non-relevant docs from the query's own test.svm pool with the
           highest query-term overlap ("hard"), and --n-rand other non-relevant docs ("rand").
           -> candidates.jsonl.gz (+ its sha256 in candidates.sha256)
  score    score candidates.jsonl.gz with one model (MaxSim) -> <tag>/scores.tsv.gz + <tag>/run.json
           Refuses to overwrite an existing <tag>/ unless --force.
  compare  read two <tag>/ dirs -> compare.md (metrics, paired differences, runtime, disagreements)

Label 0 in Istella22 means "not judged relevant"; some hard negatives may be unjudged relevant docs.

Needs pylate (not a project dependency), so run with:
  PYENV_VERSION=3.11.15 uv run --no-project --python 3.11 --with pylate --with einops \
      python scripts/istella22_colbert_check.py score --model colbert-ir/colbertv2.0 --tag colbertv2
"""

import argparse
import gzip
import hashlib
import json
import math
import random
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/istella22"
DIST = ROOT / "dist"
TOK = re.compile(r"\w+", re.UNICODE)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ---------------------------------------------------------------- build
def build(args):
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    cand_path = out / "candidates.jsonl.gz"
    if cand_path.exists() and not args.force:
        sys.exit(f"{cand_path} exists; pass --force to rebuild (this invalidates earlier score runs)")

    labels, qids = [], []
    with gzip.open(RAW / "test.svm.gz", "rt") as f:
        for line in f:
            a = line.split(None, 2)
            labels.append(int(a[0]))
            qids.append(str(int(a[1].split(":", 1)[1])))
    pool = defaultdict(list)  # qid -> [(doc_id, label)]
    with gzip.open(DIST / "istella22_test_rows.tsv.gz", "rt") as f:
        next(f)
        for line in f:
            r, q, d = line.split()
            pool[q].append((d, labels[int(r)]))
    qtext = {}
    with gzip.open(DIST / "istella22_test_queries.jsonl.gz", "rt") as f:
        for line in f:
            q = json.loads(line)
            qtext[q["query_id"]] = q["text"]

    rng = random.Random(args.seed)
    eligible = sorted((q for q, c in pool.items() if any(l > 0 for _, l in c) and q in qtext), key=int)
    chosen = sorted(rng.sample(eligible, min(args.n_queries, len(eligible))), key=int)
    print(f"{len(eligible)} queries with a relevant doc; chose {len(chosen)}", flush=True)

    need = {d for q in chosen for d, _ in pool[q]}
    docs = {}
    with gzip.open(DIST / "istella22_test_docs.jsonl.gz", "rt") as f:
        for line in f:
            i = line.index('"doc_id": "') + 11
            did = line[i:line.index('"', i)]
            if did in need:
                d = json.loads(line)
                docs[did] = (f'{d["title"]}. {d["text"]}'.strip(), d.get("lang", ""))
    print(f"loaded text for {len(docs):,} pool docs", flush=True)

    n_rows = 0
    with gzip.open(cand_path, "wt") as fout:
        for q in chosen:
            qset = set(TOK.findall(qtext[q].lower()))
            pos = [(d, l) for d, l in pool[q] if l > 0]
            rng.shuffle(pos)
            pos = pos[: args.max_pos]
            neg = [d for d, l in pool[q] if l == 0]
            rng.shuffle(neg)  # random tie-break for the overlap sort below
            ov = {d: len(qset & set(TOK.findall(docs[d][0].lower()))) / max(len(qset), 1) for d in neg}
            hard = sorted(neg, key=lambda d: -ov[d])[: args.n_hard]
            rest = [d for d in neg if d not in set(hard)]
            rand = rng.sample(rest, min(args.n_rand, len(rest)))
            rows = [(d, l, "pos") for d, l in pos] + [(d, 0, "hard") for d in hard] + [(d, 0, "rand") for d in rand]
            for d, l, kind in rows:
                fout.write(json.dumps({
                    "qid": q, "query": qtext[q], "doc_id": d, "label": l, "kind": kind,
                    "overlap": round(ov.get(d, len(qset & set(TOK.findall(docs[d][0].lower()))) / max(len(qset), 1)), 3),
                    "lang": docs[d][1], "doc": docs[d][0],
                }, ensure_ascii=False) + "\n")
                n_rows += 1
    (out / "candidates.sha256").write_text(sha256(cand_path) + "\n")
    meta = vars(args) | {"out": str(args.out), "n_rows": n_rows, "queries": chosen}
    meta.pop("func", None)
    (out / "candidates.json").write_text(json.dumps(meta, indent=1))
    print(f"wrote {cand_path}: {len(chosen)} queries, {n_rows:,} rows")


# ---------------------------------------------------------------- score
def load_candidates(out: Path):
    rows = [json.loads(l) for l in gzip.open(out / "candidates.jsonl.gz", "rt")]
    return rows, (out / "candidates.sha256").read_text().strip()


def score(args):
    import torch
    from pylate import models

    rows, cand_sha = load_candidates(args.out)
    if sha256(args.out / "candidates.jsonl.gz") != cand_sha:
        sys.exit("candidates.jsonl.gz does not match candidates.sha256")
    run_dir = args.out / args.tag
    if run_dir.exists() and not args.force:
        sys.exit(f"{run_dir} exists; refusing to overwrite (use another --tag or --force)")
    by_q = defaultdict(list)
    for r in rows:
        by_q[r["qid"]].append(r)
    qids = list(by_q)[: args.max_queries] if args.max_queries else list(by_q)

    dev = args.device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    t0 = time.time()
    kw = {}
    if "jina" in args.model:
        kw = dict(query_prefix="[QueryMarker]", document_prefix="[DocumentMarker]",
                  attend_to_expansion_tokens=True, trust_remote_code=True)
    model = models.ColBERT(model_name_or_path=args.model, device=dev, document_length=args.doc_len, **kw)
    t_load = time.time() - t0

    run_dir.mkdir(parents=True, exist_ok=True)
    t1 = time.time()
    n_docs = 0
    with gzip.open(run_dir / "scores.tsv.gz", "wt") as f:
        f.write("qid\tdoc_id\tlabel\tkind\tscore\n")
        for i, q in enumerate(qids):
            cs = by_q[q]
            qv = torch.nn.functional.normalize(torch.as_tensor(np.asarray(
                model.encode([cs[0]["query"]], is_query=True, show_progress_bar=False)[0]), dtype=torch.float32), dim=-1)
            dvs = model.encode([c["doc"] for c in cs], is_query=False, batch_size=args.batch, show_progress_bar=False)
            for c, dv in zip(cs, dvs):
                dv = torch.nn.functional.normalize(torch.as_tensor(np.asarray(dv), dtype=torch.float32), dim=-1)
                s = (qv @ dv.T).max(1).values.sum().item()
                f.write(f'{q}\t{c["doc_id"]}\t{c["label"]}\t{c["kind"]}\t{s:.6f}\n')
            n_docs += len(cs)
            if (i + 1) % 10 == 0:
                el = time.time() - t1
                print(f"  {i + 1}/{len(qids)} queries, {n_docs:,} docs, {el / n_docs:.3f} s/doc, {el / 60:.1f} min", flush=True)
    t_score = time.time() - t1
    info = {
        "model": args.model, "tag": args.tag, "device": dev, "doc_len": args.doc_len, "batch": args.batch,
        "candidates_sha256": cand_sha, "n_queries": len(qids), "n_docs": n_docs,
        "load_s": round(t_load, 1), "score_s": round(t_score, 1), "s_per_doc": round(t_score / n_docs, 4),
        "torch": torch.__version__, "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (run_dir / "run.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1))


# ---------------------------------------------------------------- compare
def dcg(ls, k):
    return sum((2 ** l - 1) / math.log2(i + 2) for i, l in enumerate(ls[:k]))


def per_query(df_rows):
    """df_rows: list of (doc_id, label, kind, score) for one query -> metric dict + ranking."""
    order = sorted(df_rows, key=lambda r: -r[3])
    ls = [r[1] for r in order]
    ideal = sorted(ls, reverse=True)
    m = {f"ndcg@{k}": dcg(ls, k) / dcg(ideal, k) for k in (5, 10)}
    m["mrr"] = next((1 / (i + 1) for i, l in enumerate(ls) if l > 0), 0.0)
    pos = [r[3] for r in df_rows if r[1] > 0]
    for kind in ("hard", "rand"):
        neg = [r[3] for r in df_rows if r[2] == kind]
        m[f"acc_{kind}"] = float(np.mean([p > n for p in pos for n in neg])) if pos and neg else float("nan")
    return m, [r[0] for r in order]


def is_empty(doc: str) -> bool:
    return len(doc.strip(" .")) < 5


def ranks(x):
    return np.argsort(np.argsort(x))


def compare(args):
    rows, cand_sha = load_candidates(args.out)
    meta = {r["doc_id"]: r for r in rows}
    qtext = {r["qid"]: r["query"] for r in rows}
    runs, infos = [], []
    for tag in args.tags:
        info = json.loads((args.out / tag / "run.json").read_text())
        if info["candidates_sha256"] != cand_sha:
            sys.exit(f"{tag} was scored on a different candidate file")
        sc = defaultdict(list)
        with gzip.open(args.out / tag / "scores.tsv.gz", "rt") as f:
            next(f)
            for line in f:
                q, d, l, k, s = line.rstrip("\n").split("\t")
                if args.drop_empty and is_empty(meta[d]["doc"]):
                    continue
                sc[q].append((d, int(l), k, float(s)))
        runs.append(sc)
        infos.append(info)
    # a query needs >=1 relevant and >=1 non-relevant doc for the metrics to mean anything
    qs = sorted((q for q in set(runs[0]) & set(runs[1])
                 if {l > 0 for _, l, _, _ in runs[0][q]} == {True, False}), key=int)
    A, B = args.tags
    pm = [{q: per_query(r[q]) for q in qs} for r in runs]

    rng = np.random.default_rng(0)
    L = [f"# ColBERT head-to-head on Istella22: `{A}` vs `{B}`", "",
         f"{len(qs)} queries, {sum(len(runs[0][q]) for q in qs):,} query–doc pairs, identical candidates "
         f"(sha256 `{cand_sha[:12]}`){'; docs with no text dropped' if args.drop_empty else ''}. "
         f"Queries without both a relevant and a non-relevant doc are skipped. Paired 95% CI: bootstrap over queries (10,000 resamples).", "",
         f"| metric | {A} | {B} | {B} − {A} [95% CI] | {B} wins / ties / losses |", "|---|---|---|---|---|"]
    for key in ("ndcg@5", "ndcg@10", "mrr", "acc_hard", "acc_rand"):
        a = np.array([pm[0][q][0][key] for q in qs])
        b = np.array([pm[1][q][0][key] for q in qs])
        ok = ~(np.isnan(a) | np.isnan(b))
        a, b = a[ok], b[ok]
        d = b - a
        boot = d[rng.integers(0, len(d), (10000, len(d)))].mean(1)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        L.append(f"| {key} | {a.mean():.3f} | {b.mean():.3f} | {d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}] | "
                 f"{(d > 1e-9).sum()} / {(abs(d) <= 1e-9).sum()} / {(d < -1e-9).sum()} |")
    L += ["", "`acc_hard` / `acc_rand`: share of (relevant, non-relevant) pairs ranked correctly, against hard "
          "(high query-term overlap) and random negatives from the same pool.", "",
          "## Runtime", "", "| run | model | device | load s | score s | s/doc |", "|---|---|---|---|---|---|"]
    for i in infos:
        L.append(f'| {i["tag"]} | `{i["model"]}` | {i["device"]} | {i["load_s"]} | {i["score_s"]} | {i["s_per_doc"]} |')

    top1 = np.mean([pm[0][q][1][0] == pm[1][q][1][0] for q in qs])
    top5 = np.mean([len(set(pm[0][q][1][:5]) & set(pm[1][q][1][:5])) / 5 for q in qs])
    sp = []
    for q in qs:
        sa = {d: s for d, _, _, s in runs[0][q]}
        sb = {d: s for d, _, _, s in runs[1][q]}
        ds = list(sa)
        sp.append(np.corrcoef(ranks([sa[d] for d in ds]), ranks([sb[d] for d in ds]))[0, 1])
    L += ["", "## Where the rankings disagree", "",
          f"- Same top-1 doc: {100 * top1:.0f}% of queries", f"- Mean top-5 overlap: {100 * top5:.0f}%",
          f"- Spearman correlation of scores within a query: median {np.median(sp):.2f}, min {np.min(sp):.2f}", ""]
    emp = {r["doc_id"] for r in rows if is_empty(r["doc"])}
    if emp and not args.drop_empty:
        L.append(f"- Docs with no text: {len(emp)} candidates "
                 f"({sum(meta[d]['label'] > 0 for d in emp)} relevant). Mean rank percentile (0 = top) and count in top 5:")
        for j, tag in enumerate(args.tags):
            pct = [pm[j][q][1].index(d) / len(pm[j][q][1]) for q in qs for d in pm[j][q][1] if d in emp]
            in5 = sum(d in emp for q in qs for d in pm[j][q][1][:5])
            L.append(f"  - {tag}: {np.mean(pct):.2f}, {in5} in top 5")
        L.append("")

    def top_kinds(k):
        out = []
        for j in (0, 1):
            c = defaultdict(int)
            for q in qs:
                for d in pm[j][q][1][:k]:
                    c[meta[d]["kind"]] += 1
            tot = sum(c.values())
            out.append(", ".join(f"{kk} {100 * c[kk] / tot:.0f}%" for kk in ("pos", "hard", "rand")))
        return out
    ka, kb = top_kinds(5)
    L += [f"- What fills the top 5 — {A}: {ka}; {B}: {kb}", ""]

    gaps = sorted(qs, key=lambda q: -abs(pm[1][q][0]["ndcg@5"] - pm[0][q][0]["ndcg@5"]))[: args.n_examples]
    L += [f"### {len(gaps)} queries with the largest NDCG@5 gap", ""]
    for q in gaps:
        L.append(f'**q{q} "{qtext[q]}"**: NDCG@5 {A} {pm[0][q][0]["ndcg@5"]:.2f}, {B} {pm[1][q][0]["ndcg@5"]:.2f}')
        for j, tag in enumerate(args.tags):
            L.append(f"- {tag} top 3:")
            for d in pm[j][q][1][:3]:
                r = meta[d]
                L.append(f'  - [{r["kind"]}, label {r["label"]}, {r["lang"]}] {r["doc"][:90]}')
        L.append("")
    md = "\n".join(L)
    (args.out / f"compare_{A}_vs_{B}{'_noempty' if args.drop_empty else ''}.md").write_text(md)
    print(md)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=DIST / "istella22_colbert_check")
    sub = ap.add_subparsers(required=True)
    b = sub.add_parser("build")
    b.add_argument("--n-queries", type=int, default=100)
    b.add_argument("--max-pos", type=int, default=20)
    b.add_argument("--n-hard", type=int, default=20)
    b.add_argument("--n-rand", type=int, default=20)
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--force", action="store_true")
    b.set_defaults(func=build)
    s = sub.add_parser("score")
    s.add_argument("--model", required=True)
    s.add_argument("--tag", required=True, help="output subfolder name, e.g. colbertv2 or jina")
    s.add_argument("--max-queries", type=int, default=None, help="only the first N queries (timing test)")
    s.add_argument("--doc-len", type=int, default=256)
    s.add_argument("--batch", type=int, default=32)
    s.add_argument("--device", default=None)
    s.add_argument("--force", action="store_true")
    s.set_defaults(func=score)
    c = sub.add_parser("compare")
    c.add_argument("tags", nargs=2)
    c.add_argument("--n-examples", type=int, default=8)
    c.add_argument("--drop-empty", action="store_true", help="drop candidates whose text is empty")
    c.set_defaults(func=compare)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
