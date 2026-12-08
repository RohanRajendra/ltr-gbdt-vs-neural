"""ColBERT features for every Istella22 test query-doc pair, row-aligned with test.svm (GPU job).

Inputs (from scripts/istella22_extract_text.py), in --data-dir:
  istella22_test_docs.jsonl.gz, istella22_test_queries.jsonl.gz, istella22_test_rows.tsv.gz
Output, in --out:
  istella22_colbert_features.npy  float32, shape (n_test_rows, 5), row i = line i of test.svm.gz
  run.json                        model, settings, GPU, timings, input checksums
  progress.json + features.partial.npy   checkpoint; rerun the same command to resume

Columns (query tokens = the 32 ColBERT query embeddings; content tokens = the query's real
word pieces, i.e. not [CLS], [SEP], the query marker or the [MASK] padding):
  0 maxsim    standard ColBERT score: sum over all 32 query tokens of the max cosine sim to a doc token
  1 mean_max  mean over content tokens of that per-token max
  2 max_max   max over content tokens of that per-token max
  3 coverage  share of content tokens whose max sim exceeds --sim-threshold (0.5)
  4 doc_empty 1 if the doc has no text; then columns 0-3 are NaN (LightGBM treats NaN as missing)
Rows outside the selected queries (with --qids / --max-queries) stay NaN in every column.

Each unique doc is encoded once (984,272 docs for 1,501,704 rows), longest first, in chunks.
Doc text = "<title>. <text>" (text already cut to 180 words), max --doc-len tokens.

Colab: use scripts/istella22_colbert_colab.ipynb (pinned env in its own venv, GPU self-test, then the run).
"""

import argparse
import gzip
import hashlib
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
COLS = ["maxsim", "mean_max", "max_max", "coverage", "doc_empty"]


def file_sig(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()[:16]


def is_empty(doc: str) -> bool:
    return len(doc.strip(" .")) < 5


def save_atomic(path: Path, write):
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        write(f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, default=ROOT / "dist")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", default="colbert-ir/colbertv2.0")
    ap.add_argument("--doc-len", type=int, default=256)
    ap.add_argument("--chunk-docs", type=int, default=16384, help="docs encoded between checkpoints")
    ap.add_argument("--batch", type=int, default=128, help="doc encoding batch size")
    ap.add_argument("--row-batch", type=int, default=2048, help="query-doc pairs per similarity batch")
    ap.add_argument("--sim-threshold", type=float, default=0.5)
    ap.add_argument("--device", default=None)
    ap.add_argument("--no-fp16", action="store_true", help="keep fp32 on CUDA")
    ap.add_argument("--fp16", action="store_true", help="use fp16 on any device (testing the CUDA path)")
    ap.add_argument("--qids", default=None, help="comma-separated query ids (testing)")
    ap.add_argument("--max-queries", type=int, default=None, help="seeded sample of N queries, as in extract_text")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--stop-after-chunks", type=int, default=None, help="exit after N chunks (testing resume)")
    args = ap.parse_args()
    t_start = time.time()

    dev = args.device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    fp16 = (dev == "cuda" and not args.no_fp16) or args.fp16
    gpu = torch.cuda.get_device_name(0) if dev == "cuda" else dev
    print(f"device {dev} ({gpu}), fp16={fp16}", flush=True)

    # ---- rows, queries, docs
    paths = {k: args.data_dir / f"istella22_test_{k}" for k in ("rows.tsv.gz", "queries.jsonl.gz", "docs.jsonl.gz")}
    sigs = {k: file_sig(p) for k, p in paths.items()}
    rows_q, rows_d = [], []
    with gzip.open(paths["rows.tsv.gz"], "rt") as f:
        next(f)
        for i, line in enumerate(f):
            r, q, d = line.split()
            assert int(r) == i, "rows file must list every test.svm row in order (run extract_text without --max-queries)"
            rows_q.append(q)
            rows_d.append(d)
    n_rows = len(rows_q)
    all_q = sorted(set(rows_q), key=int)
    if args.qids:
        chosen = set(args.qids.split(","))
    elif args.max_queries:
        chosen = set(random.Random(args.seed).sample(all_q, args.max_queries))
    else:
        chosen = set(all_q)
    qtext = {}
    with gzip.open(paths["queries.jsonl.gz"], "rt") as f:
        for line in f:
            o = json.loads(line)
            if o["query_id"] in chosen:
                qtext[o["query_id"]] = o["text"]
    qids = sorted(chosen, key=int)
    assert set(qids) <= set(qtext), "missing query text"
    q_index = {q: i for i, q in enumerate(qids)}
    sel = np.array([q in q_index for q in rows_q])
    need = {d for d, s in zip(rows_d, sel) if s}

    docs = {}
    with gzip.open(paths["docs.jsonl.gz"], "rt") as f:
        for line in f:
            i = line.index('"doc_id": "') + 11
            did = line[i:line.index('"', i)]
            if did in need:
                o = json.loads(line)
                docs[did] = f'{o["title"]}. {o["text"]}'.strip()
    missing = need - set(docs)
    assert not missing, f"{len(missing)} docs have no text, e.g. {next(iter(missing))}"
    empty = {d for d, t in docs.items() if is_empty(t)}
    order = sorted((d for d in docs if d not in empty), key=lambda d: (-len(docs[d].split()), d))
    chunks = [order[i:i + args.chunk_docs] for i in range(0, len(order), args.chunk_docs)]
    print(f"{len(qids):,} queries, {sel.sum():,} rows, {len(docs):,} docs ({len(empty):,} empty), "
          f"{len(chunks)} chunks; loaded in {time.time() - t_start:.0f}s", flush=True)

    # rows of each doc
    doc_rows = {}
    for i in np.flatnonzero(sel):
        doc_rows.setdefault(rows_d[i], []).append(i)
    rows_qi = np.array([q_index.get(q, -1) for q in rows_q])

    # ---- checkpoint
    args.out.mkdir(parents=True, exist_ok=True)
    key = {"model": args.model, "doc_len": args.doc_len, "chunk_docs": args.chunk_docs, "fp16": fp16,
           "sim_threshold": args.sim_threshold, "qids_sig": hashlib.sha256(",".join(qids).encode()).hexdigest()[:16],
           "inputs": sigs, "n_chunks": len(chunks)}
    prog_p, part_p = args.out / "progress.json", args.out / "features.partial.npy"
    feats = np.full((n_rows, len(COLS)), np.nan, dtype=np.float32)
    done, chunk_log = 0, []
    if prog_p.exists():
        prog = json.loads(prog_p.read_text())
        if prog["key"] != key:
            raise SystemExit(f"{prog_p} is from a different run setup; use another --out.\n{prog['key']}\n{key}")
        feats = np.load(part_p)
        done, chunk_log = prog["done_chunks"], prog["chunk_log"]
        print(f"resuming after chunk {done}/{len(chunks)}", flush=True)
    for d in empty:
        for i in doc_rows[d]:
            feats[i, :4] = np.nan
            feats[i, 4] = 1.0

    # ---- model and queries
    from pylate import models
    kw = {}
    if "jina" in args.model:
        kw = dict(query_prefix="[QueryMarker]", document_prefix="[DocumentMarker]",
                  attend_to_expansion_tokens=True, trust_remote_code=True)
    model = models.ColBERT(model_name_or_path=args.model, device=dev, document_length=args.doc_len, **kw)
    if fp16:
        model.half()
    model.eval()
    tok = model.tokenizer
    qlist = [qtext[q] for q in qids]
    with torch.no_grad():
        Q = torch.stack([torch.as_tensor(e) for e in model.encode(qlist, is_query=True, batch_size=256,
                                                                   show_progress_bar=False)]).to(dev)
    Q = torch.nn.functional.normalize(Q.float(), dim=-1).to(torch.float16 if fp16 else torch.float32)
    tq = model.tokenize(qlist, is_query=True)
    special = {tok.cls_token_id, tok.sep_token_id, tok.convert_tokens_to_ids(model.query_prefix)}
    ids, am = tq["input_ids"], tq["attention_mask"].bool()
    content = am & ~torch.isin(ids, torch.tensor(sorted(special)))
    assert content.shape == Q.shape[:2], (content.shape, Q.shape)
    content = content.to(dev)
    n_content = content.sum(1).clamp(min=1).float()
    print(f"queries encoded: {tuple(Q.shape)}, content tokens per query: median {int(n_content.median())}", flush=True)

    # ---- docs, chunk by chunk
    t_run = time.time()
    for c in range(done, len(chunks)):
        t0 = time.time()
        cd = chunks[c]
        with torch.no_grad():
            embs = model.encode([docs[d] for d in cd], is_query=False, batch_size=args.batch,
                                show_progress_bar=False, convert_to_numpy=False)
        t_enc = time.time() - t0
        L = max(len(e) for e in embs)
        D = torch.zeros((len(cd), L, Q.shape[-1]), dtype=Q.dtype, device=dev)
        dmask = torch.zeros((len(cd), L), dtype=torch.bool, device=dev)
        for j, e in enumerate(embs):
            e = torch.as_tensor(e, device=dev)
            D[j, : e.shape[0]] = torch.nn.functional.normalize(e.float(), dim=-1).to(Q.dtype)
            dmask[j, : e.shape[0]] = True
        del embs
        r_idx = np.array([i for d in cd for i in doc_rows[d]])
        r_dl = np.array([j for j, d in enumerate(cd) for _ in doc_rows[d]])
        with torch.no_grad():
            for s in range(0, len(r_idx), args.row_batch):
                ri = r_idx[s:s + args.row_batch]
                qi = torch.as_tensor(rows_qi[ri], device=dev)
                di = torch.as_tensor(r_dl[s:s + args.row_batch], device=dev)
                sim = torch.einsum("bqh,blh->bql", Q[qi], D[di]).float()
                sim.masked_fill_(~dmask[di][:, None, :], float("-inf"))
                pt = sim.max(-1).values  # (b, 32) per-query-token max
                cm = content[qi]
                out = torch.stack([
                    pt.sum(1),
                    (pt * cm).sum(1) / n_content[qi],
                    pt.masked_fill(~cm, float("-inf")).max(1).values,
                    ((pt > args.sim_threshold) & cm).sum(1) / n_content[qi],
                    torch.zeros(len(ri), device=dev),
                ], 1)
                feats[ri] = out.cpu().numpy()
        del D, dmask
        dt = time.time() - t0
        chunk_log.append({"chunk": c, "docs": len(cd), "rows": int(len(r_idx)), "max_tokens": int(L),
                          "encode_s": round(t_enc, 1), "total_s": round(dt, 1)})
        save_atomic(part_p, lambda f: np.save(f, feats))
        prog_p.write_text(json.dumps({"key": key, "done_chunks": c + 1, "chunk_log": chunk_log}, indent=1))
        el = time.time() - t_run
        left = sum(len(x) for x in chunks[c + 1:])
        rate = sum(len(chunks[k]) for k in range(done, c + 1)) / el
        print(f"chunk {c + 1}/{len(chunks)}: {len(cd):,} docs (max {L} tok) in {dt:.0f}s, {len(cd) / dt:.0f} docs/s; "
              f"ETA {left / rate / 60:.0f} min", flush=True)
        if args.stop_after_chunks and c + 1 - done >= args.stop_after_chunks:
            print("stopping early (--stop-after-chunks)")
            return

    # ---- finish
    bad = sel & np.isnan(feats[:, 4])
    assert not bad.any(), f"{bad.sum()} selected rows have no features"
    np.save(args.out / "istella22_colbert_features.npy", feats)
    total_docs = sum(x["docs"] for x in chunk_log)
    total_s = sum(x["total_s"] for x in chunk_log)
    info = {
        "columns": COLS, "shape": list(feats.shape), "model": args.model, "device": dev, "gpu": gpu, "fp16": fp16,
        "doc_len": args.doc_len, "sim_threshold": args.sim_threshold, "n_queries": len(qids),
        "n_rows_scored": int(sel.sum()), "n_docs_encoded": total_docs, "n_docs_empty": len(empty),
        "n_rows_empty_doc": int((feats[:, 4] == 1).sum()), "scoring_s": round(total_s, 1),
        "docs_per_s": round(total_docs / max(total_s, 1e-9), 1), "inputs": sigs,
        "torch": torch.__version__, "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
        "resumed": done > 0,
    }
    (args.out / "run.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
