"""Extract Istella22 test-set text for ColBERT scoring.

Streams docs.jsonl.gz once and keeps only docs that appear in test-svm-docIds.gz
(for the selected queries). Each doc's text is truncated to its first --max-words words.

Outputs (in --out-dir, default dist/):
  istella22_test_docs{tag}.jsonl.gz     {"doc_id", "title", "text", "lang"}
  istella22_test_queries{tag}.jsonl.gz  {"query_id", "text"}
  istella22_test_rows{tag}.tsv.gz       row, qid, doc_id  (row = 0-based line in test.svm.gz)
where tag is "" for all queries and "_q{N}" for --max-queries N.

Usage:
  python scripts/istella22_extract_text.py                     # all 2,198 test queries
  python scripts/istella22_extract_text.py --max-queries 500   # seeded subset
  python scripts/istella22_extract_text.py --max-queries 500 --max-lines 500000  # smoke test
"""

import argparse
import gzip
import json
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PREFIX = b'{"doc_id":"'


def read_rows(raw: Path):
    """Return a list of (qid, doc_id) per test.svm row, in file order."""
    with gzip.open(raw / "test.svm.gz", "rt") as fs, gzip.open(raw / "test-svm-docIds.gz", "rt") as fd:
        rows = []
        for svm_line, doc_line in zip(fs, fd, strict=True):
            qid = str(int(svm_line.split(None, 2)[1].split(":", 1)[1]))  # "qid:000263" -> "263"
            rows.append((qid, doc_line.strip()))
    return rows


def open_docs_stream(path: Path):
    """Decompress with an external gzip/pigz process (much faster than Python's gzip)."""
    tool = shutil.which("pigz") or shutil.which("gzip")
    proc = subprocess.Popen([tool, "-dc", str(path)], stdout=subprocess.PIPE, bufsize=1 << 24)
    return proc


def truncate_words(text: str, n: int) -> str:
    words = text.split()
    return " ".join(words[:n])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, default=ROOT / "data/raw/istella22")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "dist")
    ap.add_argument("--max-queries", type=int, default=None, help="seeded sample of N test queries")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-words", type=int, default=180)
    ap.add_argument("--max-lines", type=int, default=None, help="stop after N lines of docs.jsonl (smoke test)")
    args = ap.parse_args()

    t0 = time.time()
    rows = read_rows(args.raw)
    all_qids = sorted({q for q, _ in rows}, key=int)
    print(f"test.svm: {len(rows):,} rows, {len(all_qids):,} queries ({time.time() - t0:.0f}s)", flush=True)

    if args.max_queries and args.max_queries < len(all_qids):
        chosen = set(random.Random(args.seed).sample(all_qids, args.max_queries))
        tag = f"_q{args.max_queries}"
    else:
        chosen = set(all_qids)
        tag = ""
    sel_rows = [(i, q, d) for i, (q, d) in enumerate(rows) if q in chosen]
    wanted = {d.encode() for _, _, d in sel_rows}
    print(f"selected {len(chosen):,} queries, {len(sel_rows):,} rows, {len(wanted):,} unique docs", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    suffix = tag + ("_partial" if args.max_lines else "")

    # rows file: lets the scoring step map results back to test.svm order
    with gzip.open(args.out_dir / f"istella22_test_rows{suffix}.tsv.gz", "wt") as f:
        f.write("row\tqid\tdoc_id\n")
        for i, q, d in sel_rows:
            f.write(f"{i}\t{q}\t{d}\n")

    # queries file
    n_q = 0
    with gzip.open(args.raw / "queries.test.jsonl.gz", "rt") as fin, \
            gzip.open(args.out_dir / f"istella22_test_queries{suffix}.jsonl.gz", "wt") as fout:
        for line in fin:
            q = json.loads(line)
            if str(q["query_id"]) in chosen:
                fout.write(json.dumps({"query_id": str(q["query_id"]), "text": q["text"]}, ensure_ascii=False) + "\n")
                n_q += 1
    if n_q != len(chosen):
        print(f"WARNING: found text for {n_q} of {len(chosen)} queries", file=sys.stderr)

    # stream docs once
    proc = open_docs_stream(args.raw / "docs.jsonl.gz")
    found = set()
    langs = {}
    n_lines = 0
    t1 = time.time()
    out_path = args.out_dir / f"istella22_test_docs{suffix}.jsonl.gz"
    with gzip.open(out_path, "wt", compresslevel=6) as fout:
        for line in proc.stdout:
            n_lines += 1
            if line.startswith(PREFIX):
                did = line[11:line.index(b'"', 11)]
            else:  # unexpected key order: fall back to a full parse
                did = json.loads(line)["doc_id"].encode()
            if did in wanted and did not in found:
                d = json.loads(line)
                lang = d.get("lang", "")
                langs[lang] = langs.get(lang, 0) + 1
                fout.write(json.dumps({
                    "doc_id": d["doc_id"],
                    "title": d.get("title", "") or "",
                    "text": truncate_words(d.get("text", "") or "", args.max_words),
                    "lang": lang,
                }, ensure_ascii=False) + "\n")
                found.add(did)
                if len(found) == len(wanted):
                    print("all wanted docs found; stopping early", flush=True)
                    break
            if n_lines % 500_000 == 0:
                el = time.time() - t1
                print(f"  {n_lines:,} lines, {len(found):,}/{len(wanted):,} found, "
                      f"{n_lines / el:,.0f} lines/s, {el / 60:.1f} min", flush=True)
            if args.max_lines and n_lines >= args.max_lines:
                break
    proc.kill()
    proc.wait()

    el = time.time() - t1
    print(f"done: {n_lines:,} lines in {el / 60:.1f} min; found {len(found):,}/{len(wanted):,} docs "
          f"({100 * len(found) / max(len(wanted), 1):.1f}%)")
    top = sorted(langs.items(), key=lambda kv: -kv[1])[:8]
    print("doc languages:", ", ".join(f"{k or '?'} {100 * v / max(len(found), 1):.1f}%" for k, v in top))
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
