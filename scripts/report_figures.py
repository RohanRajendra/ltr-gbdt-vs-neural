"""Figure 1 of the final report: long lists and scoring cost (WEB30K).

Reads only results/final/ (written by analyze.py), so it needs no model runs:
  (a) DASALC minus LambdaMART test NDCG@5 by documents per query (quartiles), with 95% CIs
      (per_query.csv, rows "docs/query");
  (b) the same gap on queries with more than 200 documents, DASALC trained on lists cut to 200
      vs whole lists (list_size.md);
  (c) test NDCG@5 against CPU scoring time per query (latency.md).
Writes results/final/fig_lists_cost.pdf (vector, for LaTeX) and .png (preview).

Run: uv run python scripts/report_figures.py
"""
from __future__ import annotations

import csv
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

FINAL = Path(__file__).resolve().parents[1] / "results" / "final"
TREES, NEURAL = "#257de0", "#f47230"  # fixed per model across panels (validated pair)
INK, MUTED, GRID = "#1a1a1a", "#5c5c5c", "#d9d9d9"
GAP_LABEL = "DASALC \u2212 LambdaMART\n(test NDCG@5 points)"


def num(s: str) -> float:
    return float(s.replace("−", "-").replace("±", "").replace("+", "").replace("%", ""))


def md_rows(path: Path) -> list[list[str]]:
    rows = []
    for line in path.read_text().splitlines():
        if line.startswith("|") and not line.startswith("|---"):
            rows.append([c.strip() for c in line.strip().strip("|").split("|")])
    return rows


def quartiles():
    with open(FINAL / "per_query.csv") as f:
        rows = [r for r in csv.DictReader(f) if r["dataset"] == "WEB30K" and r["split by"] == "docs/query"]
    return ([r["bucket"] for r in rows], [num(r["DASALC − λMART"]) for r in rows],
            [num(r["95% CI"]) for r in rows])


def long_list_fix():
    rows = md_rows(FINAL / "list_size.md")
    head = rows[0]
    col = head.index(">200 docs: ens − λMART")
    got = {r[0]: num(r[col]) for r in rows[1:] if r[0] in ("lists cut to 200", "whole lists")}
    return got["lists cut to 200"], got["whole lists"]


def latency():
    rows = md_rows(FINAL / "latency.md")
    head = rows[0]
    ms, nd = head.index("ms per query"), head.index("test NDCG@5")
    out = {}
    for r in rows[1:]:
        if r[0].startswith("λMART (chosen)"):
            out["trees"] = (num(r[ms]), num(r[nd]))
        elif r[0].startswith("λMART, first 300"):
            out["trees300"] = (num(r[ms]), num(r[nd]))
        elif r[0].startswith("DASALC"):
            out["neural"] = (num(r[ms]), num(r[nd]))
    return out


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
        ax.spines[side].set_linewidth(0.6)
    ax.tick_params(colors=MUTED, labelcolor=INK, width=0.6, length=3)
    ax.yaxis.grid(True, color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)


def bar_labels(ax, xs, vals, offset, spans=None):
    """Value at the bar's end, beyond its error bar when there is one."""
    spans = spans or [0] * len(vals)
    for x, v, e in zip(xs, vals, spans):
        y = v + e + offset if v >= 0 else v - e - offset
        ax.text(x, y, f"{v:+.2f}".replace("-", "\u2212"), ha="center",
                va="bottom" if v >= 0 else "top", fontsize=7, color=INK)


def main():
    plt.rcParams.update({"font.size": 7.5, "font.family": "serif", "axes.titlesize": 8,
                         "axes.labelsize": 7.5, "axes.titlelocation": "left"})
    fig, axes = plt.subplots(1, 3, figsize=(7.9, 2.05), gridspec_kw={"width_ratios": [1.45, 1.0, 1.2]})

    # (a) gap by list length
    ax = axes[0]
    names, gap, ci = quartiles()
    xs = range(len(names))
    ax.bar(xs, gap, width=0.62, color=NEURAL, yerr=ci, error_kw=dict(ecolor=MUTED, elinewidth=0.7, capsize=2))
    ax.axhline(0, color=INK, linewidth=0.7)
    ax.set_xticks(list(xs), names)
    ax.set_xlabel("documents per query (each bar: a quarter of the queries)")
    ax.set_ylabel(GAP_LABEL)
    ax.set_title("(a) Gap by list length", color=INK)
    bar_labels(ax, list(xs), gap, 0.08, ci)
    lo, hi = min(g - c for g, c in zip(gap, ci)) - 0.55, max(g + c for g, c in zip(gap, ci)) + 0.95
    ax.set_ylim(lo, hi)
    cue = dict(fontsize=6.5, color=MUTED, ha="center")
    # Which side of zero means what, in the empty top-left and bottom-left corners.
    cue.update(ha="left", transform=ax.transAxes)
    ax.text(0.02, 0.97, "\u25b2 DASALC better", va="top", **cue)
    ax.text(0.02, 0.03, "\u25bc LambdaMART better", va="bottom", **cue)
    style(ax)

    # (b) the fix on queries with > 200 documents
    ax = axes[1]
    cut, whole = long_list_fix()
    ax.bar([0, 1], [cut, whole], width=0.55, color=NEURAL)
    ax.axhline(0, color=INK, linewidth=0.7)
    ax.set_xticks([0, 1], ["lists cut to 200", "whole lists"])
    ax.set_xlabel("DASALC trained on")
    ax.set_ylabel(GAP_LABEL)
    ax.set_ylim(min(cut, whole) * 1.3, 0.4)
    ax.set_title("(b) Queries with over 200 docs", color=INK)
    bar_labels(ax, [0, 1], [cut, whole], 0.08)
    style(ax)

    # (c) accuracy vs scoring cost
    ax = axes[2]
    lat = latency()
    ax.scatter(*lat["trees"], s=34, color=TREES, zorder=3, edgecolors="white", linewidths=1.2)
    ax.scatter(*lat["trees300"], s=34, facecolors="white", edgecolors=TREES, linewidths=1.4, zorder=3)
    ax.scatter(*lat["neural"], s=34, color=NEURAL, zorder=3, edgecolors="white", linewidths=1.2)
    ax.set_xscale("log")
    ax.set_xlim(1, 120)
    ax.set_xticks([1, 10, 100], ["1", "10", "100"])
    ax.set_ylim(47.9, 50.5)
    ax.set_xlabel("CPU ms per query (log scale)")
    ax.set_ylabel("test NDCG@5")
    ax.set_title("(c) Accuracy vs. scoring cost", color=INK)
    lbl = dict(fontsize=7, color=INK, va="center")
    ax.annotate(f"LambdaMART, 1000 trees\n{lat['trees'][1]:.2f}, {lat['trees'][0]:.2f} ms",
                lat["trees"], xytext=(-8, 0), textcoords="offset points", ha="right", **lbl)
    ax.annotate(f"300 trees\n{lat['trees300'][1]:.2f}, {lat['trees300'][0]:.2f} ms",
                lat["trees300"], xytext=(7, 0), textcoords="offset points", ha="left", **lbl)
    ax.annotate(f"DASALC\n{lat['neural'][1]:.2f}, {lat['neural'][0]:.2f} ms",
                lat["neural"], xytext=(7, 0), textcoords="offset points", ha="left", **lbl)
    ax.xaxis.grid(True, color=GRID, linewidth=0.5)
    style(ax)

    fig.tight_layout(w_pad=1.2)
    for ext in ("pdf", "png"):
        fig.savefig(FINAL / f"fig_lists_cost.{ext}", dpi=220, bbox_inches="tight")
    print(f"wrote {FINAL / 'fig_lists_cost.pdf'}")


if __name__ == "__main__":
    main()
