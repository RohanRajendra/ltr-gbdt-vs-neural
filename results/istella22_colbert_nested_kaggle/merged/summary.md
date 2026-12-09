# Istella22: LambdaMART with ColBERTv2 features (5-fold CV on the test queries)

2,198 test queries (all have a relevant doc), official folds [440, 440, 440, 439, 439]. LightGBM lambdarank. Nested CV: for each test fold, every (leaves, lr) is trained on 3 of the 4 training folds with early stopping on the 4th, in all 4 rotations; the config with the best mean validation NDCG@5 is refit on all 4 training folds with the mean early-stopping tree count. Seeds [0, 1, 2]; NDCG is averaged over seeds per query.

| features | NDCG@1 | NDCG@5 | NDCG@10 | NDCG@5 seed std | pooled NDCG@5 | trees (median) |
|---|---|---|---|---|---|---|
| base (220 Istella22 features) | 59.54 ± 2.20 | 72.30 ± 1.41 | 76.31 ± 1.05 | 0.45 | 72.30 | 447 |
| colbert (5 ColBERT features) | 33.76 ± 2.01 | 45.26 ± 2.23 | 50.18 ± 1.96 | 0.23 | 45.25 | 113 |
| both (all 225) | 60.77 ± 2.28 | 73.50 ± 1.19 | 77.45 ± 1.00 | 0.34 | 73.50 | 499 |
| reference: ColBERT maxsim alone, no training | 34.30 ± 1.87 | 45.11 ± 2.00 | 49.72 ± 1.91 |  | 45.11 |  |

Mean ± std over the 5 folds. Seed std: std over seeds of a fold's NDCG@5, averaged over folds. Pooled: mean over all queries (each is tested in exactly one fold).

## Significance

| comparison | metric | mean gain | 95% CI (bootstrap) | t-test p (queries) | Wilcoxon p | better / worse / tied queries | t-test p (5 folds) |
|---|---|---|---|---|---|---|---|
| both − base | NDCG@5 | +1.21 | [+0.77, +1.65] | 8.9e-08 | 2.1e-07 | 991 / 768 / 439 | 0.017 |
| both − base | NDCG@10 | +1.14 | [+0.76, +1.53] | 7.7e-09 | 1.4e-06 | 994 / 835 / 369 | 0.008 |
| both − colbert | NDCG@5 | +28.25 | [+26.89, +29.61] | 8.5e-268 | 2.9e-224 | 1669 / 343 / 186 | 0.000 |
| both − colbert | NDCG@10 | +27.27 | [+25.99, +28.55] | 7.2e-281 | 1.0e-237 | 1708 / 321 / 169 | 0.000 |
| base − colbert | NDCG@5 | +27.04 | [+25.62, +28.48] | 1.9e-237 | 2.2e-201 | 1624 / 405 / 169 | 0.000 |
| base − colbert | NDCG@10 | +26.13 | [+24.81, +27.47] | 8.7e-249 | 9.6e-213 | 1649 / 392 / 157 | 0.000 |

Gains in NDCG points. Per-query tests use the seed-averaged NDCG of each query.

## Per fold (NDCG@5, seed-averaged) and chosen config

| fold | base | colbert | both | base config | colbert config | both config |
|---|---|---|---|---|---|---|
| 1 | 72.59 | 43.50 | 73.79 | l63 lr0.1 | l7 lr0.05 | l63 lr0.05 |
| 2 | 71.34 | 45.11 | 73.69 | l63 lr0.1 | l7 lr0.1 | l63 lr0.1 |
| 3 | 70.98 | 42.79 | 71.90 | l200 lr0.1 | l7 lr0.05 | l63 lr0.05 |
| 4 | 72.03 | 46.71 | 73.01 | l63 lr0.05 | l7 lr0.1 | l63 lr0.05 |
| 5 | 74.56 | 48.18 | 75.14 | l63 lr0.05 | l7 lr0.05 | l63 lr0.1 |

## Every grid config (seed 0), mean over folds

Test NDCG@5 of every config, to show how much the inner-validation choice matters. Only the chosen configs enter the tables above.

| features | leaves | lr | vali NDCG@5 | test NDCG@5 | trees (median) | hit tree cap | chosen in folds |
|---|---|---|---|---|---|---|---|
| base | 7 | 0.05 | 71.21 | 71.39 | 795 | 0 | - |
| base | 7 | 0.1 | 71.27 | 71.16 | 480 | 0 | - |
| base | 15 | 0.05 | 71.82 | 71.80 | 534 | 0 | - |
| base | 15 | 0.1 | 71.69 | 71.20 | 358 | 0 | - |
| base | 63 | 0.05 | 72.40 | 72.68 | 447 | 0 | 4,5 |
| base | 63 | 0.1 | 72.12 | 71.88 | 376 | 0 | 1,2 |
| base | 200 | 0.05 | 72.11 | 72.57 | 384 | 0 | - |
| base | 200 | 0.1 | 72.19 | 72.26 | 336 | 0 | 3 |
| base | 500 | 0.05 | 71.45 | 71.97 | 416 | 0 | - |
| base | 500 | 0.1 | 71.60 | 71.76 | 377 | 0 | - |
| base | 1000 | 0.05 | 71.12 | 71.35 | 478 | 0 | - |
| base | 1000 | 0.1 | 71.48 | 71.85 | 492 | 0 | - |
| colbert | 7 | 0.05 | 45.65 | 45.25 | 104 | 0 | 1,3,5 |
| colbert | 7 | 0.1 | 45.62 | 45.13 | 91 | 0 | 2,4 |
| colbert | 15 | 0.05 | 45.46 | 45.10 | 75 | 0 | - |
| colbert | 15 | 0.1 | 45.38 | 45.13 | 43 | 0 | - |
| colbert | 63 | 0.05 | 44.62 | 44.37 | 64 | 0 | - |
| colbert | 63 | 0.1 | 44.43 | 44.17 | 32 | 0 | - |
| colbert | 200 | 0.05 | 43.22 | 43.35 | 37 | 0 | - |
| colbert | 200 | 0.1 | 42.97 | 42.88 | 26 | 0 | - |
| colbert | 500 | 0.05 | 40.89 | 41.76 | 32 | 0 | - |
| colbert | 500 | 0.1 | 40.40 | 41.07 | 25 | 0 | - |
| colbert | 1000 | 0.05 | 38.68 | 39.35 | 38 | 0 | - |
| colbert | 1000 | 0.1 | 38.27 | 38.60 | 26 | 0 | - |
| both | 7 | 0.05 | 72.38 | 72.30 | 701 | 0 | - |
| both | 7 | 0.1 | 72.37 | 72.00 | 465 | 0 | - |
| both | 15 | 0.05 | 72.76 | 72.79 | 502 | 0 | - |
| both | 15 | 0.1 | 72.61 | 72.59 | 268 | 0 | - |
| both | 63 | 0.05 | 73.49 | 73.50 | 499 | 0 | 1,3,4 |
| both | 63 | 0.1 | 73.24 | 73.32 | 385 | 0 | 2,5 |
| both | 200 | 0.05 | 73.13 | 73.25 | 398 | 0 | - |
| both | 200 | 0.1 | 73.00 | 73.47 | 310 | 0 | - |
| both | 500 | 0.05 | 72.44 | 72.72 | 354 | 0 | - |
| both | 500 | 0.1 | 72.45 | 73.04 | 299 | 0 | - |
| both | 1000 | 0.05 | 72.34 | 72.45 | 422 | 0 | - |
| both | 1000 | 0.1 | 72.51 | 72.98 | 416 | 0 | - |

## Inner-validation NDCG@5 of every config (nested CV), mean over test folds

Each test fold's score is the mean over its 4 inner validation folds; this is what the choice was based on.

| features | leaves | lr | inner NDCG@5 | trees (median) | chosen in folds |
|---|---|---|---|---|---|
| base | 7 | 0.05 | 71.21 | 753 | - |
| base | 7 | 0.1 | 71.27 | 417 | - |
| base | 15 | 0.05 | 71.82 | 576 | - |
| base | 15 | 0.1 | 71.69 | 381 | - |
| base | 63 | 0.05 | 72.40 | 365 | 4,5 |
| base | 63 | 0.1 | 72.12 | 336 | 1,2 |
| base | 200 | 0.05 | 72.11 | 351 | - |
| base | 200 | 0.1 | 72.19 | 357 | 3 |
| base | 500 | 0.05 | 71.45 | 389 | - |
| base | 500 | 0.1 | 71.60 | 260 | - |
| base | 1000 | 0.05 | 71.12 | 457 | - |
| base | 1000 | 0.1 | 71.48 | 458 | - |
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
| colbert | 1000 | 0.1 | 38.27 | 24 | - |
| both | 7 | 0.05 | 72.38 | 722 | - |
| both | 7 | 0.1 | 72.37 | 472 | - |
| both | 15 | 0.05 | 72.76 | 438 | - |
| both | 15 | 0.1 | 72.61 | 306 | - |
| both | 63 | 0.05 | 73.49 | 454 | 1,3,4 |
| both | 63 | 0.1 | 73.24 | 310 | 2,5 |
| both | 200 | 0.05 | 73.13 | 373 | - |
| both | 200 | 0.1 | 73.00 | 274 | - |
| both | 500 | 0.05 | 72.44 | 328 | - |
| both | 500 | 0.1 | 72.45 | 238 | - |
| both | 1000 | 0.05 | 72.34 | 404 | - |
| both | 1000 | 0.1 | 72.51 | 449 | - |

## Feature importance in the combined model (share of total split gain)

ColBERT features together: 50.8% of the gain (5 of 225 features). Averaged over folds and seeds of the chosen configs.

| feature | gain share | rank of 225 |
|---|---|---|
| maxsim | 41.28% | 1 |
| mean_max | 1.76% | 8 |
| max_max | 7.63% | 2 |
| coverage | 0.15% | 83 |
| doc_empty | 0.00% | 225 |

Top 10 features overall: maxsim (41.3%), max_max (7.6%), f4 (7.2%), f196 (4.5%), f1 (2.7%), f190 (2.4%), f194 (2.1%), mean_max (1.8%), f144 (1.4%), f211 (1.4%)

## Runtime

Total LightGBM training time, all runs (inner validation runs included): base 906 min, colbert 76 min, both 877 min (930 runs). Wall-clock time on Kaggle CPU sessions (4 CPUs, 5 jobs at once); not a controlled benchmark.
