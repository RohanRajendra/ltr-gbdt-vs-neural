# Empty-query rule

Queries with no relevant document have no ideal DCG. Rules: `one` scores them 1 (LightGBM's default), `zero` scores them 0 (TF-Ranking), `skip` leaves them out (this report).

## Empty test queries

| dataset | test queries | empty | share |
|---|---|---|---|
| WEB30K | 6306 | 189 | 3.00% |
| Yahoo | 6983 | 248 | 3.55% |
| Istella | 9799 | 14 | 0.14% |
| Istella-S | 6562 | 34 | 0.52% |
| WEB10K | 2000 | 72 | 3.60% |
| MQ2007 | 336 | 46 | 13.69% |
| MQ2008 | 156 | 51 | 32.69% |

## Main rows, NDCG@5 under each rule

| dataset | model | one | zero | skip |
|---|---|---|---|---|
| WEB30K | λMART (ours) | 51.54 | 48.54 | 50.04 |
| WEB30K | DASALC σ=1.5 (long_h512) | 46.34 | 43.34 | 44.68 |
| WEB30K | DASALC σ=1.5-ens | 46.71 | 43.71 | 45.06 |
| WEB30K | DASALC σ=0 (p_h512_noise0) | 50.52 | 47.52 | 48.99 |
| WEB30K | DASALC σ=0-ens | 51.60 | 48.60 | 50.10 |
| Yahoo | λMART (ours) | 76.12 | 72.56 | 75.24 |
| Yahoo | DASALC σ=1.5 (long_h512) | 72.53 | 68.98 | 71.52 |
| Yahoo | DASALC σ=1.5-ens | 73.05 | 69.50 | 72.06 |
| Yahoo | DASALC σ=0 (long_h512_noise0) | 73.45 | 69.90 | 72.47 |
| Yahoo | DASALC σ=0-ens | 74.27 | 70.72 | 73.33 |
| Istella | λMART (ours) | 71.21 | 71.06 | 71.16 |
| Istella | DASALC σ=1.5 (long_h512) | 57.44 | 57.30 | 57.38 |
| Istella | DASALC σ=1.5-ens | 58.13 | 57.99 | 58.07 |
| Istella | DASALC σ=0 (long_h512_noise0) | 65.19 | 65.05 | 65.14 |
| Istella | DASALC σ=0-ens | 67.05 | 66.91 | 67.01 |
| Istella-S | λMART (ours) | 72.08 | 71.56 | 71.93 |
| Istella-S | DASALC σ=1.5 (long_h512) | 62.88 | 62.37 | 62.69 |
| Istella-S | DASALC σ=1.5-ens | 63.50 | 62.99 | 63.31 |
| Istella-S | DASALC σ=0 (p_h512_noise0) | 68.39 | 67.87 | 68.22 |
| Istella-S | DASALC σ=0-ens | 70.09 | 69.57 | 69.93 |
| WEB10K | λMART (ours) | 49.59 | 45.99 | 47.71 |
| WEB10K | DASALC σ=1.5 (p_h512) | 45.63 | 42.03 | 43.60 |
| WEB10K | DASALC σ=0 (p_h512_noise0) | 48.31 | 44.71 | 46.38 |
| MQ2007 | λMART (ours) | 58.37 | 44.68 | 51.77 |
| MQ2007 | DASALC σ=1.5 (p_h512) | 55.07 | 41.38 | 47.95 |
| MQ2007 | DASALC σ=0 (p_h512_noise0) | 56.91 | 43.22 | 50.08 |
| MQ2008 | λMART (ours) | 76.95 | 44.26 | 65.75 |
| MQ2008 | DASALC σ=1.5 (p_h512) | 75.64 | 42.95 | 63.81 |
| MQ2008 | DASALC σ=0 (p_h512_noise0) | 73.01 | 40.32 | 59.91 |

## Our λMART minus the paper's λMART (NDCG@5 points)

Istella has almost no empty queries, so its gap barely depends on the rule; a rule that brings WEB30K's gap close to Istella's is the one consistent with the paper's numbers.

| dataset | one | zero | skip |
|---|---|---|---|
| WEB30K | +1.88 | -1.12 | +0.38 |
| Yahoo | +1.91 | -1.65 | +1.03 |
| Istella | -0.03 | -0.18 | -0.08 |

WEB30K's gap is closest to Istella's under `skip` (+0.38 vs -0.08).
