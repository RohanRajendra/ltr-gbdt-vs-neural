# Phase 2: Colab sessions (Dec 7 night – Dec 8, user + agent)

Colab is the main GPU path. Kaggle runs duplicates of A and B; use whichever finishes first.
Each session is self-contained: upload, run, **download `outputs.zip`**, close.

## Every session, step by step
1. Open `notebooks/colab_runner.ipynb` in Colab (File → Upload notebook).
2. Runtime → Change runtime type → **T4 GPU**. Run the first cell; `nvidia-smi` must show a T4.
3. Upload `dist/code.zip` and the session's data zip (left sidebar → Files → Upload, or the
   upload cell). Large files (~1 GB) take 5–15 min; keep the tab open.
4. Set `SUITE = "..."` in the top cell and run all cells.
5. The runner refreshes `outputs.zip` after every config. If the session runs long,
   download it every hour or so.
6. At the end, or if Colab warns about time: **download `outputs.zip` before anything else.**
   Colab deletes everything when the runtime stops.
7. On the laptop, ask the agent to unpack and check it. The agent runs
   `unzip -n ~/Downloads/outputs.zip -d results/` (`-n`: never overwrite a finished result),
   checks every JSON has test NDCG plus a `.npy`, and reports what's missing.
8. The agent lists the new result files to commit and gives paste-ready `git add` / `git commit`
   commands. The user commits.

If a session drops mid-run: start a new one, upload the same files plus the partial
`outputs.zip`, and unzip it into `/content/results`. The runner skips configs that are done.

## Session A: WEB30K DASALC (~2 h)
- Data: `dist/data_web30k.zip` (0.9 GB). Suite: `dasalc_web30k`.
- Order: paper config (hidden 512, 60 epochs) → hidden 1024 → hidden 2048 → noise 0 → seeds 1, 2
  of the paper config.
- Watch: if hidden 2048 isn't clearly better on vali after its run, skip nothing; it's
  already the last size. If time is short, use `--only` to run the seeds first, because the
  ensemble and variance matter more for the report than the size sweep.

## Session B: Yahoo and Istella-S DASALC (~1.5 h)
- Data: `dist/data_yahoo.zip` + `dist/data_istella_s.zip`. Suite: `dasalc_yahoo_istellas`.
- Check the log line says `log1p off` for Yahoo (the paper leaves Yahoo untransformed).

## Session C: training-size test on WEB30K (~1 h)
- Data: `dist/data_web30k.zip`. Suite: `dasalc_trainfrac_web30k`, run with the best config
  from A (the agent fills it into `configs/suites.py` after reading A's results; commit first).
- The matching LightGBM runs (`lgbm_trainfrac_web30k`) are on the laptop.

## Session D (stretch): ColBERTv2, see `06_stretch_colbert.md`
Only if the go decision at Dec 8 noon is yes.

## Done when
- A, B and C results are in `results/`, checked and committed (or Kaggle's copy is used instead).
- `results/final/provenance.md` says which platform produced each result.
