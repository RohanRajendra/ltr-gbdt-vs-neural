# Phase 4: report support (Dec 8 night – Dec 9; the user writes, the agent assists)

## The deal
- The report is the user's. The agent helps by agreeing the structure, drafting one section at a
  time for the user to rewrite, handling all LaTeX, and checking every number and claim.
- Work **one section at a time**: outline the points → the user agrees → draft → the user edits →
  improve together → next section. Don't draft ahead.
- Plain, short language. No filler. Every number comes from `results/final/facts.md`.
- Claude never commits. After each section: paste-ready `git add tex/report.tex` + commit message.
- Course rule note: the course says the report is written without an LLM. The user decided drafts
  are fine because they write the final text. Don't argue it again; respect it.

## What the grader looks for (from the course page)
- Track 1: reproduce the central result at a feasible scale; **compare with 3–5 most relevant
  related works**; **explain conceptually why the new idea helps**; **if numbers don't match,
  explain why**.
- A section **comparing results with an external ground truth** (the paper's numbers, a
  baseline, a hand-checked case).
- Full marks: specific project, real ground-truth comparison, report shows understanding in
  the user's own words.

## Proposed structure (agree it with the user first)
1. Introduction: the question, the claim being tested, what was done.
2. Background: learning to rank, NDCG, LambdaMART (lambdas), DASALC's four ideas
   (log1p, noise, self-attention, latent cross) and why each should help.
3. Related work: Dato et al. 2022 (Istella22), Jeunen et al. 2023 (ShareChat), Lyzhin et
   al. 2023, McElfresh et al. 2023, Shwartz-Ziv & Armon 2022. PDFs in `docs/papers/`.
4. Setup: datasets table, splits, tuning protocol (validation only), compute.
5. Results vs the paper (ground truth): main table, ensemble, significance.
6. Why numbers differ: tuning budget, model size and epochs, empty-query rule, the Istella
   validation split, single runs vs ensembles.
7. Analysis: crossover (dataset traits, training size), cost (latency).
8. Checks of correctness: the hand check of lambdas, our NDCG vs LightGBM's, the bug found and fixed.
9. Extension (or why it was cut).
10. Critique and conclusion.

## LaTeX
- New file `tex/report.tex`, copying the preamble and style of `tex/checkpoint.tex` (same as the
  proposal). Tables with `booktabs`; figures from `results/final/*.png` via `\includegraphics`.
- Bibliography: a small `thebibliography` block, or `tex/refs.bib` if the user wants BibTeX.
- Build: `cd tex && latexmk -pdf -outdir=build report.tex`. After each change, check for
  `!` errors and overfull boxes, render the pages to PNG and look at them.
- Page limit: ask the user (none was stated for the final report).

## Checks before submission
- Every number in the text appears in `facts.md` (grep both).
- Tables match `results/final/main_table.md` exactly.
- All figures render; all references are cited.
- The user has read the whole PDF and can explain every section.
