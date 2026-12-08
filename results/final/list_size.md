# List-size test: WEB30K DASALC σ=0 trained on whole lists

Both rows use identical settings (`_long_h512_noise0` from session E vs `_long_h512_noise0_full` from session F) except the
training list size: 200 documents sampled per query, or every document. Test NDCG@5, skip rule; "mean" is
over the seeds, "ens" averages the seeds' scores; λMART = the grid winner (50.04).
Validation NDCG@5 is the mean over seeds.

| DASALC σ=0 trained on | seeds | vali NDCG@5 | stopped by | all queries: mean | all queries: ens | all queries: ens − λMART | ≤200 docs: mean | ≤200 docs: ens | ≤200 docs: ens − λMART | >200 docs: mean | >200 docs: ens | >200 docs: ens − λMART |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| lists cut to 200 | 3 | 50.42 | patience, patience, patience | 49.00 | 49.80 | -0.24 | 49.61 | 50.37 | +0.11 | 43.79 | 44.84 | -3.31 |
| whole lists | 3 | 50.55 | patience, patience, patience | 49.01 | 50.11 | +0.07 | 49.50 | 50.54 | +0.28 | 44.71 | 46.39 | -1.76 |

## Whole lists minus cut lists (ensembles, paired t-test per query)

| queries | n | difference | p |
|---|---|---|---|
| all queries | 6117 | +0.31 | 1.2e-02 |
| ≤200 docs | 5483 | +0.17 | 2.0e-01 |
| >200 docs | 634 | +1.54 | 6.3e-05 |
