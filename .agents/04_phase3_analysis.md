# Phase 3: collect and analyse (Dec 8, agent)

Goal: every number the report needs lives in `results/final/`, produced by one script and
checked. Numbers and checks only, no report prose.

## 1. Collect (cutoff Dec 8, 8 pm)
- For each Kaggle kernel: `kaggle kernels status`, and if complete,
  `kaggle kernels output rohanrajendra12/<kernel> -p results/kaggle_<suite>`; then move results into
  `results/lgbm/` and `results/dasalc/` like Colab outputs. Delete code copies and caches that
  Kaggle bundled (as was done for Istella before).
- Prefer the first finished copy of each config, and record platform + time in
  `results/final/provenance.md`.
- **At the cutoff, apply the fallbacks:**
  - no tuned Istella LightGBM → use `results/lgbm/istella_f1.json` (one fixed setting);
  - no Istella DASALC → leave it out and say so;
  - no tuned WEB30K DASALC → use the `_v2_noise0` pilot.

## 2. `scripts/analyze.py` → `results/final/`
1. **Main table** (`main_table.{csv,md}`): dataset × model, NDCG@1/5/10 (skip rule) next to the
   paper's numbers from Table 3 and Table 8 (copy them from `docs/papers/Qin_et_al_...pdf`).
   LightGBM = grid winner chosen on **validation** (never test). DASALC = best vali config, plus
   DASALC-ens = the mean of the 3 seeds' test scores (the paper averages 3–5 runs).
2. **Empty-query rule** (`empty_rule.md`): the same main rows under one / zero / skip. Then
   compare the tuned LightGBM's gap to the paper on Istella (rule-free: 0.14% empty) with
   WEB30K under each rule, and state which rule is more consistent.
3. **Significance** (`significance.md`): paired two-tailed t-test on per-query NDCG@5 (skip),
   LightGBM vs DASALC and LightGBM vs DASALC-ens, per dataset. Rebuild per-query NDCG from
   the saved `.npy` scores, using `load_split` labels/groups. Also the std over the 3 seeds.
4. **Crossover** (`crossover.{csv,md}`): per dataset, the number of features, mean docs per query,
   training queries, label distribution, and the LightGBM − DASALC gap at NDCG@5.
5. **Training size** (`train_size.png`, `.csv`): NDCG@5 vs training fraction (0.1, 0.3, 1.0)
   for both models on WEB30K.
6. **Latency** (`latency.md`): load the saved models on the laptop CPU, single thread, and time
   scoring all test queries of WEB30K. Report ms per query for LightGBM vs DASALC.
   Same machine for both.
7. **Facts sheet** (`facts.md`): one line per claim the report might make, with the number and
   the file it came from. Phase 4 checks text against this.

Use `dataviz` / matplotlib defaults for plots; keep them simple (one message per figure).

## 3. Verification (agent)
- Re-run: our NDCG vs LightGBM's built-in NDCG (must match under `one`); split sizes vs the
  paper's Table 1 (WEB30K, Yahoo, Istella test 9,799).
- Spot-check 3 table numbers by hand from the raw JSON.
- Every row of `main_table` has its provenance.
- `pytest` passes.

## Done when
`results/final/` is complete and committed by the user (agent gives the commands).
