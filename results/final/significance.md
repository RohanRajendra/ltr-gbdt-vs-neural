# Significance: λMART vs DASALC, per-query NDCG@5

Paired two-tailed t-test on per-query NDCG@5 over the test queries that have a relevant document
(skip rule). Each seed is tested on its own against λMART; the column shows the largest (least
significant) p-value of the seeds. Positive gaps mean λMART is better. Seed spread: see the
"NDCG@5 seed std" column of main_table.md.

| dataset | DASALC | seeds | queries | λMART − DASALC (mean over seeds) | largest p over seeds | λMART − ens | p (ens) |
|---|---|---|---|---|---|---|---|
| WEB30K | DASALC σ=1.5 | 3 | 6117 | +5.36 | 1.1e-98 | +4.98 | 4.1e-91 |
| WEB30K | DASALC σ=0 | 3 | 6117 | +1.05 | 1.4e-05 | -0.06 | 7.6e-01 |
| Yahoo | DASALC σ=1.5 | 3 | 6735 | +3.72 | 1.7e-65 | +3.18 | 2.5e-57 |
| Yahoo | DASALC σ=0 | 3 | 6735 | +2.76 | 4.6e-40 | +1.91 | 4.4e-26 |
| Istella | DASALC σ=1.5 | 3 | 9785 | +13.78 | 0.0e+00 | +13.09 | 0.0e+00 |
| Istella | DASALC σ=0 | 3 | 9785 | +6.02 | 1.6e-225 | +4.16 | 2.8e-156 |
| Istella-S | DASALC σ=1.5 | 3 | 6528 | +9.24 | 4.4e-304 | +8.62 | 1.5e-281 |
| Istella-S | DASALC σ=0 | 3 | 6528 | +3.71 | 5.1e-76 | +2.00 | 3.0e-29 |
| WEB10K | DASALC σ=1.5 | 1 | 1928 | +4.11 | 4.9e-22 |  |  |
| WEB10K | DASALC σ=0 | 1 | 1928 | +1.34 | 7.4e-05 |  |  |
| MQ2007 | DASALC σ=1.5 | 1 | 290 | +3.82 | 2.7e-03 |  |  |
| MQ2007 | DASALC σ=0 | 1 | 290 | +1.69 | 1.7e-01 |  |  |
| MQ2008 | DASALC σ=1.5 | 1 | 105 | +1.94 | 3.6e-01 |  |  |
| MQ2008 | DASALC σ=0 | 1 | 105 | +5.85 | 1.4e-02 |  |  |
