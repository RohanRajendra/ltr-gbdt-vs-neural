# Istella22: LambdaMART with ColBERTv2 features (5-fold CV on the test queries)

2,198 test queries (all have a relevant doc), official folds [440, 440, 440, 439, 439]. LightGBM lambdarank. Nested CV: for each test fold, every (leaves, lr) is trained on 3 of the 4 training folds with early stopping on the 4th, in all 4 rotations; the config with the best mean validation NDCG@5 is refit on all 4 training folds with the mean early-stopping tree count. Seeds [0, 1, 2]; NDCG is averaged over seeds per query.

| features | NDCG@1 | NDCG@5 | NDCG@10 | NDCG@5 seed std | pooled NDCG@5 | trees (median) |
|---|---|---|---|---|---|---|
| base (220 Istella22 features) | 60.08 ± 1.93 | 72.56 ± 1.22 | 76.56 ± 0.95 | 0.34 | 72.56 | 476 |
| colbert (5 ColBERT features) | 33.76 ± 2.01 | 45.26 ± 2.23 | 50.18 ± 1.96 | 0.23 | 45.25 | 113 |
| both (all 225) | 60.84 ± 2.12 | 73.52 ± 1.06 | 77.40 ± 0.91 | 0.26 | 73.52 | 499 |
| reference: ColBERT maxsim alone, no training | 34.30 ± 1.87 | 45.11 ± 2.00 | 49.72 ± 1.91 |  | 45.11 |  |

Mean ± std over the 5 folds. Seed std: std over seeds of a fold's NDCG@5, averaged over folds. Pooled: mean over all queries (each is tested in exactly one fold).

## Significance

| comparison | metric | mean gain | 95% CI (bootstrap) | t-test p (queries) | Wilcoxon p | better / worse / tied queries | t-test p (5 folds) |
|---|---|---|---|---|---|---|---|
| both − base | NDCG@5 | +0.97 | [+0.52, +1.42] | 2.4e-05 | 5.6e-05 | 958 / 784 / 456 | 0.004 |
| both − base | NDCG@10 | +0.84 | [+0.45, +1.24] | 3.1e-05 | 2.3e-04 | 983 / 841 / 374 | 0.012 |
| both − colbert | NDCG@5 | +28.27 | [+26.91, +29.64] | 3.2e-267 | 6.0e-224 | 1667 / 341 / 190 | 0.000 |
| both − colbert | NDCG@10 | +27.22 | [+25.92, +28.49] | 3.5e-279 | 3.6e-236 | 1705 / 317 / 176 | 0.000 |
| base − colbert | NDCG@5 | +27.30 | [+25.88, +28.74] | 5.9e-240 | 2.8e-203 | 1627 / 398 / 173 | 0.000 |
| base − colbert | NDCG@10 | +26.38 | [+25.04, +27.73] | 8.4e-252 | 1.0e-214 | 1652 / 385 / 161 | 0.000 |

Gains in NDCG points. Per-query tests use the seed-averaged NDCG of each query.

## Per fold (NDCG@5, seed-averaged) and chosen config

| fold | base | colbert | both | base config | colbert config | both config |
|---|---|---|---|---|---|---|
| 1 | 72.51 | 43.50 | 73.66 | l63 lr0.1 | l7 lr0.05 | l63 lr0.05 |
| 2 | 72.41 | 45.11 | 73.64 | l63 lr0.05 | l7 lr0.1 | l63 lr0.1 |
| 3 | 71.27 | 42.79 | 72.03 | l200 lr0.1 | l7 lr0.05 | l63 lr0.05 |
| 4 | 72.03 | 46.71 | 73.28 | l63 lr0.05 | l7 lr0.1 | l63 lr0.05 |
| 5 | 74.56 | 48.18 | 75.01 | l63 lr0.05 | l7 lr0.05 | l63 lr0.1 |

## Every grid config (seed 0), mean over folds

Test NDCG@5 of every config, to show how much the inner-validation choice matters. Only the chosen configs enter the tables above.

| features | leaves | lr | vali NDCG@5 | test NDCG@5 | trees (median) | hit tree cap | chosen in folds |
|---|---|---|---|---|---|---|---|
| (no config has a seed-0 test run in every fold: final models were fit only for the chosen configs) |  |  |  |  |  |  |  |

## Inner-validation NDCG@5 of every config (nested CV), mean over test folds

Each test fold's score is the mean over its 4 inner validation folds; this is what the choice was based on.

| features | leaves | lr | inner NDCG@5 | trees (median) | chosen in folds |
|---|---|---|---|---|---|
| base | 7 | 0.05 | 71.22 | 804 | - |
| base | 7 | 0.1 | 71.33 | 427 | - |
| base | 15 | 0.05 | 71.82 | 576 | - |
| base | 15 | 0.1 | 71.69 | 381 | - |
| base | 63 | 0.05 | 72.40 | 365 | 2,4,5 |
| base | 63 | 0.1 | 72.08 | 336 | 1 |
| base | 200 | 0.05 | 72.13 | 351 | - |
| base | 200 | 0.1 | 72.22 | 359 | 3 |
| base | 500 | 0.05 | 71.43 | 368 | - |
| base | 500 | 0.1 | 71.62 | 275 | - |
| base | 1000 | 0.05 | 71.00 | 408 | - |
| base | 1000 | 0.1 | 71.46 | 448 | - |
| colbert | 7 | 0.05 | 45.65 | 106 | 1,3,5 |
| colbert | 7 | 0.1 | 45.62 | 82 | 2,4 |
| colbert | 15 | 0.05 | 45.46 | 70 | - |
| colbert | 15 | 0.1 | 45.38 | 36 | - |
| colbert | 63 | 0.05 | 44.62 | 41 | - |
| colbert | 63 | 0.1 | 44.43 | 23 | - |
| colbert | 200 | 0.05 | 43.22 | 31 | - |
| colbert | 200 | 0.1 | 42.97 | 23 | - |
| colbert | 500 | 0.05 | 40.89 | 32 | - |
| colbert | 500 | 0.1 | 40.40 | 18 | - |
| colbert | 1000 | 0.05 | 38.68 | 27 | - |
| colbert | 1000 | 0.1 | 38.27 | 25 | - |
| both | 7 | 0.05 | 72.38 | 722 | - |
| both | 7 | 0.1 | 72.35 | 472 | - |
| both | 15 | 0.05 | 72.76 | 438 | - |
| both | 15 | 0.1 | 72.61 | 306 | - |
| both | 63 | 0.05 | 73.48 | 454 | 1,3,4 |
| both | 63 | 0.1 | 73.22 | 322 | 2,5 |
| both | 200 | 0.05 | 73.09 | 373 | - |
| both | 200 | 0.1 | 72.99 | 279 | - |
| both | 500 | 0.05 | 72.40 | 328 | - |
| both | 500 | 0.1 | 72.53 | 240 | - |
| both | 1000 | 0.05 | 72.38 | 425 | - |
| both | 1000 | 0.1 | 72.59 | 482 | - |

## Feature importance in the combined model (share of total split gain)

ColBERT features together: 50.8% of the gain (5 of 225 features). Averaged over folds and seeds of the chosen configs.

| feature | gain share | rank of 225 |
|---|---|---|
| maxsim | 41.29% | 1 |
| mean_max | 1.76% | 8 |
| max_max | 7.63% | 2 |
| coverage | 0.15% | 83 |
| doc_empty | 0.00% | 225 |

Top 10 features overall: maxsim (41.3%), max_max (7.6%), f4 (7.2%), f196 (4.5%), f1 (2.7%), f190 (2.4%), f194 (2.1%), mean_max (1.8%), f144 (1.4%), f211 (1.4%)

## Runtime

Total LightGBM training time, all runs (inner validation runs included): base 213 min, colbert 36 min, both 200 min (776 runs). Wall-clock time on a shared laptop; not a controlled benchmark.
