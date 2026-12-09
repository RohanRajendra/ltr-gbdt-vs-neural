# Istella22: LambdaMART with ColBERTv2 features (5-fold CV on the test queries)

2,198 test queries (all have a relevant doc), official folds [440, 440, 440, 439, 439]. LightGBM lambdarank. For each test fold, the (leaves, lr) is chosen on a seeded 10% inner validation split of the training folds (also used for early stopping). Seeds [0, 1, 2]; NDCG is averaged over seeds per query.

| features | NDCG@1 | NDCG@5 | NDCG@10 | NDCG@5 seed std | pooled NDCG@5 | trees (median) |
|---|---|---|---|---|---|---|
| base (220 Istella22 features) | 59.30 ± 1.59 | 71.80 ± 1.26 | 75.79 ± 1.03 | 0.41 | 71.80 | 369 |
| colbert (5 ColBERT features) | 33.38 ± 1.97 | 45.07 ± 2.15 | 50.00 ± 1.94 | 0.21 | 45.06 | 78 |
| both (all 225) | 60.02 ± 2.08 | 72.67 ± 1.27 | 76.65 ± 1.12 | 0.30 | 72.66 | 275 |
| reference: ColBERT maxsim alone, no training | 34.30 ± 1.87 | 45.11 ± 2.00 | 49.72 ± 1.91 |  | 45.11 |  |

Mean ± std over the 5 folds. Seed std: std over seeds of a fold's NDCG@5, averaged over folds. Pooled: mean over all queries (each is tested in exactly one fold).

## Significance

| comparison | metric | mean gain | 95% CI (bootstrap) | t-test p (queries) | Wilcoxon p | better / worse / tied queries | t-test p (5 folds) |
|---|---|---|---|---|---|---|---|
| both − base | NDCG@5 | +0.87 | [+0.36, +1.36] | 7.2e-04 | 1.1e-02 | 938 / 834 / 426 | 0.025 |
| both − base | NDCG@10 | +0.86 | [+0.44, +1.30] | 9.3e-05 | 9.1e-04 | 966 / 870 / 362 | 0.021 |
| both − colbert | NDCG@5 | +27.60 | [+26.25, +28.95] | 1.5e-261 | 3.5e-220 | 1650 / 357 / 191 | 0.000 |
| both − colbert | NDCG@10 | +26.65 | [+25.38, +27.92] | 1.7e-276 | 5.0e-235 | 1694 / 332 / 172 | 0.000 |
| base − colbert | NDCG@5 | +26.74 | [+25.33, +28.16] | 3.5e-233 | 1.0e-197 | 1628 / 395 / 175 | 0.000 |
| base − colbert | NDCG@10 | +25.79 | [+24.45, +27.13] | 1.4e-246 | 6.5e-212 | 1664 / 377 / 157 | 0.000 |

Gains in NDCG points. Per-query tests use the seed-averaged NDCG of each query.

## Per fold (NDCG@5, seed-averaged) and chosen config

| fold | base | colbert | both | base config | colbert config | both config |
|---|---|---|---|---|---|---|
| 1 | 71.49 | 43.25 | 72.34 | l7 lr0.1 | l7 lr0.1 | l500 lr0.05 |
| 2 | 71.88 | 44.94 | 72.30 | l200 lr0.05 | l7 lr0.05 | l200 lr0.1 |
| 3 | 70.84 | 42.78 | 71.28 | l200 lr0.05 | l7 lr0.05 | l63 lr0.1 |
| 4 | 70.88 | 46.44 | 72.67 | l15 lr0.05 | l15 lr0.1 | l200 lr0.05 |
| 5 | 73.91 | 47.92 | 74.74 | l200 lr0.05 | l7 lr0.05 | l200 lr0.1 |

## Every grid config (seed 0), mean over folds

Test NDCG@5 of every config, to show how much the inner-validation choice matters. Only the chosen configs enter the tables above.

| features | leaves | lr | vali NDCG@5 | test NDCG@5 | trees (median) | hit tree cap | chosen in folds |
|---|---|---|---|---|---|---|---|
| base | 7 | 0.05 | 70.49 | 70.74 | 584 | 0 | - |
| base | 7 | 0.1 | 70.79 | 70.50 | 254 | 0 | 1 |
| base | 15 | 0.05 | 71.14 | 71.42 | 468 | 0 | 4 |
| base | 15 | 0.1 | 71.48 | 71.56 | 270 | 0 | - |
| base | 63 | 0.05 | 71.79 | 71.43 | 260 | 0 | - |
| base | 63 | 0.1 | 72.03 | 71.49 | 177 | 0 | - |
| base | 200 | 0.05 | 72.74 | 72.24 | 333 | 0 | 2,3,5 |
| base | 200 | 0.1 | 71.97 | 71.51 | 156 | 0 | - |
| base | 500 | 0.05 | 71.87 | 71.51 | 263 | 0 | - |
| base | 500 | 0.1 | 71.47 | 70.95 | 215 | 0 | - |
| base | 1000 | 0.05 | 71.30 | 70.81 | 301 | 0 | - |
| base | 1000 | 0.1 | 72.01 | 70.88 | 288 | 0 | - |
| colbert | 7 | 0.05 | 46.53 | 45.34 | 78 | 0 | 2,3,5 |
| colbert | 7 | 0.1 | 46.39 | 45.07 | 99 | 0 | 1 |
| colbert | 15 | 0.05 | 46.28 | 44.86 | 32 | 0 | - |
| colbert | 15 | 0.1 | 46.40 | 44.86 | 22 | 0 | 4 |
| colbert | 63 | 0.05 | 46.02 | 44.35 | 29 | 0 | - |
| colbert | 63 | 0.1 | 45.68 | 44.50 | 39 | 0 | - |
| colbert | 200 | 0.05 | 44.68 | 43.30 | 24 | 0 | - |
| colbert | 200 | 0.1 | 44.85 | 42.84 | 30 | 0 | - |
| colbert | 500 | 0.05 | 43.54 | 40.70 | 32 | 0 | - |
| colbert | 500 | 0.1 | 42.61 | 40.26 | 37 | 0 | - |
| colbert | 1000 | 0.05 | 40.91 | 38.25 | 89 | 0 | - |
| colbert | 1000 | 0.1 | 40.94 | 38.12 | 24 | 0 | - |
| both | 7 | 0.05 | 71.56 | 71.42 | 495 | 0 | - |
| both | 7 | 0.1 | 71.92 | 71.91 | 335 | 0 | - |
| both | 15 | 0.05 | 71.33 | 72.00 | 318 | 0 | - |
| both | 15 | 0.1 | 71.72 | 71.90 | 176 | 0 | - |
| both | 63 | 0.05 | 72.61 | 72.67 | 262 | 0 | - |
| both | 63 | 0.1 | 72.47 | 72.34 | 191 | 0 | 3 |
| both | 200 | 0.05 | 72.77 | 72.65 | 266 | 0 | 4 |
| both | 200 | 0.1 | 73.18 | 72.81 | 285 | 0 | 2,5 |
| both | 500 | 0.05 | 72.62 | 71.75 | 285 | 0 | 1 |
| both | 500 | 0.1 | 72.54 | 72.07 | 134 | 0 | - |
| both | 1000 | 0.05 | 71.91 | 71.70 | 280 | 0 | - |
| both | 1000 | 0.1 | 72.09 | 71.87 | 214 | 0 | - |

## Feature importance in the combined model (share of total split gain)

ColBERT features together: 49.3% of the gain (5 of 225 features). Averaged over folds and seeds of the chosen configs.

| feature | gain share | rank of 225 |
|---|---|---|
| maxsim | 38.57% | 1 |
| mean_max | 2.66% | 6 |
| max_max | 7.82% | 2 |
| coverage | 0.24% | 57 |
| doc_empty | 0.00% | 225 |

Top 10 features overall: maxsim (38.6%), max_max (7.8%), f4 (5.9%), f196 (4.1%), f1 (2.7%), mean_max (2.7%), f190 (2.3%), f194 (2.1%), f211 (1.5%), f8 (1.3%)

## Runtime

Total LightGBM training time, all runs (inner validation runs included): base 114 min, colbert 41 min, both 62 min (224 runs). Wall-clock time on a shared laptop; not a controlled benchmark.
