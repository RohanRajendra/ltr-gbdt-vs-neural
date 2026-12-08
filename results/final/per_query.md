# Where each model wins (per-query NDCG@5, skip rule)

λMART = the LightGBM grid winner. DASALC = the seed ensemble of the config with the better validation NDCG@5. Blend = sum of the two models' scores after z-scoring each within the query: fixed 50/50, not tuned, so it uses no test information. Oracle = per query, the better of the two (an upper bound on what choosing between them could give, not a real model).

| dataset | DASALC | queries | DASALC wins | ties | λMART wins | λMART | DASALC | 50/50 blend | blend − λMART | p (blend vs λMART) | per-query oracle |
|---|---|---|---|---|---|---|---|---|---|---|---|
| WEB30K | DASALC_p_h512_noise0-ens | 6117 | 45.3% | 11.4% | 43.3% | 50.04 | 50.10 | 51.12 | +1.08 | 1.3e-21 | 55.28 |
| Yahoo | DASALC_long_h512_noise0-ens | 6735 | 32.6% | 23.8% | 43.6% | 75.24 | 73.33 | 75.45 | +0.22 | 3.0e-02 | 78.90 |
| Istella | DASALC_long_h512_noise0-ens | 9785 | 35.6% | 7.4% | 57.0% | 71.16 | 67.01 | 71.29 | +0.13 | 2.2e-02 | 74.63 |
| Istella-S | DASALC_p_h512_noise0-ens | 6528 | 40.2% | 8.8% | 51.0% | 71.93 | 69.93 | 72.26 | +0.33 | 3.5e-09 | 76.00 |
| WEB10K | DASALC_p_h512_noise0 | 1928 | 40.8% | 11.0% | 48.2% | 47.71 | 46.38 | 48.00 | +0.28 | 1.9e-01 | 52.17 |
| MQ2007 | DASALC_p_h512_noise0 | 290 | 30.7% | 31.4% | 37.9% | 51.77 | 50.08 | 52.44 | +0.67 | 2.8e-01 | 57.74 |
| MQ2008 | DASALC_p_h512_noise0 | 105 | 30.5% | 19.0% | 50.5% | 65.75 | 59.91 | 65.68 | -0.07 | 9.5e-01 | 71.13 |

## By query type

Buckets are quartiles of the test queries (merged when equal); buckets under 20 queries are dropped. Positive DASALC − λMART means DASALC is better there. "docs/query vs train list size": DASALC trains on lists randomly cut to that many docs, so longer test lists are never seen whole in training. "Mean NDCG@5 of both" splits by query difficulty as judged by both models together.

| dataset | split by | bucket | queries | λMART | DASALC | DASALC − λMART | 95% CI | DASALC wins | λMART wins |
|---|---|---|---|---|---|---|---|---|---|
| WEB30K | docs/query | 1–77 | 1522 | 51.39 | 51.57 | +0.19 | ±0.81 | 42.0% | 39.6% |
| WEB30K | docs/query | 78–110 | 1532 | 50.94 | 51.97 | +1.03 | ±0.74 | 48.6% | 40.9% |
| WEB30K | docs/query | 111–151 | 1508 | 49.85 | 50.32 | +0.47 | ±0.74 | 47.9% | 42.7% |
| WEB30K | docs/query | 152–908 | 1555 | 48.02 | 46.59 | -1.43 | ±0.74 | 42.5% | 50.0% |
| WEB30K | relevant docs | 1–24 | 1467 | 44.19 | 44.43 | +0.24 | ±0.89 | 41.0% | 37.2% |
| WEB30K | relevant docs | 25–50 | 1540 | 49.95 | 51.37 | +1.42 | ±0.73 | 50.6% | 40.9% |
| WEB30K | relevant docs | 51–83 | 1548 | 52.48 | 52.39 | -0.09 | ±0.71 | 46.3% | 45.3% |
| WEB30K | relevant docs | 84–605 | 1562 | 53.20 | 51.90 | -1.30 | ±0.70 | 43.0% | 49.4% |
| WEB30K | max label | 1 | 357 | 34.45 | 33.91 | -0.54 | ±2.03 | 29.1% | 28.3% |
| WEB30K | max label | 2 | 1673 | 48.75 | 49.64 | +0.89 | ±0.77 | 46.3% | 40.9% |
| WEB30K | max label | 3 | 2230 | 48.56 | 48.60 | +0.04 | ±0.54 | 45.7% | 44.8% |
| WEB30K | max label | 4 | 1857 | 55.98 | 55.42 | -0.55 | ±0.72 | 46.9% | 46.6% |
| WEB30K | docs/query vs train list size | ≤200 | 5483 | 50.26 | 50.63 | +0.38 | ±0.40 | 45.8% | 42.3% |
| WEB30K | docs/query vs train list size | >200 | 634 | 48.15 | 45.47 | -2.68 | ±1.23 | 40.7% | 52.2% |
| WEB30K | mean NDCG@5 of both | <0.3 | 1327 | 16.65 | 17.10 | +0.45 | ±0.70 | 42.8% | 39.3% |
| WEB30K | mean NDCG@5 of both | 0.3–0.6 | 2584 | 45.77 | 45.51 | -0.26 | ±0.66 | 47.5% | 45.0% |
| WEB30K | mean NDCG@5 of both | 0.6–0.9 | 1960 | 72.61 | 72.86 | +0.25 | ±0.65 | 45.7% | 45.6% |
| WEB30K | mean NDCG@5 of both | ≥0.9 | 246 | 95.24 | 95.04 | -0.20 | ±0.81 | 31.3% | 29.3% |
| Yahoo | docs/query | 1–9 | 1646 | 85.44 | 84.53 | -0.91 | ±0.62 | 26.9% | 33.7% |
| Yahoo | docs/query | 10–19 | 1714 | 78.28 | 76.77 | -1.51 | ±0.67 | 34.4% | 41.5% |
| Yahoo | docs/query | 20–33 | 1596 | 70.22 | 68.66 | -1.56 | ±0.75 | 35.7% | 46.4% |
| Yahoo | docs/query | 34–129 | 1779 | 67.36 | 63.83 | -3.53 | ±0.75 | 33.4% | 52.2% |
| Yahoo | relevant docs | 1–7 | 1665 | 76.42 | 75.57 | -0.86 | ±0.81 | 30.1% | 33.9% |
| Yahoo | relevant docs | 8–13 | 1699 | 78.91 | 77.74 | -1.18 | ±0.62 | 34.5% | 39.8% |
| Yahoo | relevant docs | 14–25 | 1585 | 73.14 | 70.51 | -2.63 | ±0.73 | 33.2% | 49.2% |
| Yahoo | relevant docs | 26–109 | 1786 | 72.48 | 69.54 | -2.94 | ±0.65 | 32.8% | 51.1% |
| Yahoo | max label | 1 | 671 | 71.79 | 70.76 | -1.04 | ±1.59 | 24.0% | 28.2% |
| Yahoo | max label | 2 | 1979 | 71.51 | 70.58 | -0.94 | ±0.68 | 35.9% | 40.3% |
| Yahoo | max label | 3 | 2246 | 70.23 | 67.64 | -2.59 | ±0.61 | 36.0% | 48.3% |
| Yahoo | max label | 4 | 1839 | 86.60 | 84.17 | -2.44 | ±0.48 | 28.2% | 47.0% |
| Yahoo | docs/query vs train list size | ≤200 | 6735 | 75.24 | 73.33 | -1.91 | ±0.35 | 32.6% | 43.6% |
| Yahoo | mean NDCG@5 of both | <0.3 | 350 | 18.10 | 17.24 | -0.87 | ±1.64 | 38.6% | 42.0% |
| Yahoo | mean NDCG@5 of both | 0.3–0.6 | 1326 | 48.45 | 46.47 | -1.98 | ±1.05 | 41.0% | 48.8% |
| Yahoo | mean NDCG@5 of both | 0.6–0.9 | 2940 | 78.43 | 75.55 | -2.88 | ±0.60 | 36.1% | 50.9% |
| Yahoo | mean NDCG@5 of both | ≥0.9 | 2119 | 97.00 | 96.32 | -0.68 | ±0.23 | 21.7% | 30.3% |
| Istella | docs/query | 3–188 | 2424 | 68.37 | 65.19 | -3.19 | ±0.65 | 37.1% | 54.0% |
| Istella | docs/query | 189–391 | 2450 | 70.04 | 65.94 | -4.10 | ±0.60 | 35.7% | 57.5% |
| Istella | docs/query | 392–437 | 2006 | 72.06 | 67.17 | -4.89 | ±0.66 | 35.2% | 58.9% |
| Istella | docs/query | 438–439 | 2905 | 73.83 | 69.32 | -4.51 | ±0.51 | 34.5% | 57.9% |
| Istella | relevant docs | 1–8 | 2136 | 69.97 | 66.23 | -3.74 | ±0.74 | 34.5% | 52.0% |
| Istella | relevant docs | 9–11 | 1983 | 69.61 | 65.43 | -4.18 | ±0.66 | 37.4% | 58.2% |
| Istella | relevant docs | 12–14 | 2914 | 71.72 | 67.42 | -4.30 | ±0.54 | 36.2% | 57.5% |
| Istella | relevant docs | 15–20 | 2752 | 72.62 | 68.31 | -4.31 | ±0.52 | 34.5% | 59.6% |
| Istella | max label | 2 | 71 | 65.42 | 68.65 | +3.22 | ±3.77 | 45.1% | 32.4% |
| Istella | max label | 3 | 651 | 62.31 | 60.43 | -1.87 | ±1.40 | 37.5% | 49.5% |
| Istella | max label | 4 | 9044 | 71.90 | 67.53 | -4.37 | ±0.31 | 35.4% | 57.8% |
| Istella | docs/query vs train list size | ≤200 | 2710 | 68.62 | 65.31 | -3.31 | ±0.60 | 36.6% | 54.5% |
| Istella | docs/query vs train list size | >200 | 7075 | 72.14 | 67.66 | -4.48 | ±0.34 | 35.2% | 58.0% |
| Istella | mean NDCG@5 of both | <0.3 | 361 | 21.40 | 18.78 | -2.62 | ±1.64 | 38.2% | 51.0% |
| Istella | mean NDCG@5 of both | 0.3–0.6 | 2444 | 51.15 | 45.25 | -5.90 | ±0.75 | 36.1% | 61.0% |
| Istella | mean NDCG@5 of both | 0.6–0.9 | 5747 | 77.66 | 73.53 | -4.13 | ±0.38 | 36.1% | 58.1% |
| Istella | mean NDCG@5 of both | ≥0.9 | 1233 | 95.13 | 93.88 | -1.25 | ±0.32 | 31.3% | 46.2% |
| Istella-S | docs/query | 3–67 | 1623 | 72.23 | 69.92 | -2.30 | ±0.76 | 38.3% | 51.0% |
| Istella-S | docs/query | 68–118 | 1628 | 70.33 | 68.01 | -2.33 | ±0.69 | 39.7% | 53.0% |
| Istella-S | docs/query | 119–136 | 1588 | 72.09 | 69.98 | -2.11 | ±0.70 | 39.3% | 51.7% |
| Istella-S | docs/query | 137–182 | 1689 | 73.03 | 71.75 | -1.28 | ±0.63 | 43.5% | 48.4% |
| Istella-S | relevant docs | 1–8 | 1441 | 74.94 | 72.90 | -2.04 | ±0.83 | 36.3% | 47.7% |
| Istella-S | relevant docs | 9–11 | 1288 | 71.16 | 69.32 | -1.84 | ±0.79 | 42.6% | 50.2% |
| Istella-S | relevant docs | 12–14 | 1878 | 71.14 | 68.97 | -2.17 | ±0.62 | 41.0% | 52.2% |
| Istella-S | relevant docs | 15–20 | 1921 | 70.96 | 69.05 | -1.91 | ±0.60 | 40.8% | 52.7% |
| Istella-S | max label | 1 | 40 | 71.87 | 71.94 | +0.07 | ±6.02 | 22.5% | 22.5% |
| Istella-S | max label | 2 | 51 | 78.70 | 78.59 | -0.11 | ±4.73 | 27.5% | 43.1% |
| Istella-S | max label | 3 | 538 | 69.78 | 68.85 | -0.93 | ±1.39 | 39.2% | 47.4% |
| Istella-S | max label | 4 | 5899 | 72.07 | 69.94 | -2.13 | ±0.36 | 40.5% | 51.6% |
| Istella-S | docs/query vs train list size | ≤200 | 6528 | 71.93 | 69.93 | -2.00 | ±0.35 | 40.2% | 51.0% |
| Istella-S | mean NDCG@5 of both | <0.3 | 167 | 24.26 | 20.72 | -3.54 | ±2.11 | 35.3% | 57.5% |
| Istella-S | mean NDCG@5 of both | 0.3–0.6 | 1535 | 49.63 | 47.54 | -2.09 | ±0.89 | 43.2% | 53.2% |
| Istella-S | mean NDCG@5 of both | 0.6–0.9 | 3795 | 76.73 | 74.47 | -2.27 | ±0.46 | 41.4% | 52.4% |
| Istella-S | mean NDCG@5 of both | ≥0.9 | 1031 | 95.18 | 94.56 | -0.62 | ±0.36 | 32.4% | 41.4% |
| WEB10K | docs/query | 1–79 | 472 | 49.46 | 48.80 | -0.66 | ±1.35 | 36.9% | 42.6% |
| WEB10K | docs/query | 80–111 | 490 | 48.87 | 47.25 | -1.62 | ±1.37 | 40.4% | 49.4% |
| WEB10K | docs/query | 112–152 | 481 | 47.35 | 46.06 | -1.28 | ±1.32 | 43.0% | 48.9% |
| WEB10K | docs/query | 153–514 | 485 | 45.20 | 43.44 | -1.76 | ±1.23 | 42.7% | 51.8% |
| WEB10K | relevant docs | 1–24 | 474 | 43.19 | 41.88 | -1.31 | ±1.45 | 35.0% | 39.0% |
| WEB10K | relevant docs | 25–52 | 485 | 48.18 | 48.10 | -0.08 | ±1.28 | 43.7% | 49.3% |
| WEB10K | relevant docs | 53–84 | 483 | 50.29 | 48.96 | -1.33 | ±1.34 | 43.3% | 49.9% |
| WEB10K | relevant docs | 85–338 | 486 | 49.10 | 46.47 | -2.63 | ±1.20 | 40.9% | 54.3% |
| WEB10K | max label | 1 | 113 | 31.26 | 32.96 | +1.69 | ±3.52 | 31.9% | 23.9% |
| WEB10K | max label | 2 | 536 | 46.49 | 46.04 | -0.45 | ±1.26 | 39.9% | 44.6% |
| WEB10K | max label | 3 | 719 | 48.17 | 47.07 | -1.10 | ±1.04 | 43.0% | 50.6% |
| WEB10K | max label | 4 | 560 | 51.61 | 48.51 | -3.10 | ±1.18 | 40.5% | 53.4% |
| WEB10K | docs/query vs train list size | ≤200 | 1714 | 48.22 | 47.08 | -1.14 | ±0.70 | 40.9% | 47.3% |
| WEB10K | docs/query vs train list size | >200 | 214 | 43.61 | 40.70 | -2.92 | ±1.93 | 39.7% | 55.1% |
| WEB10K | mean NDCG@5 of both | <0.3 | 485 | 16.89 | 16.24 | -0.65 | ±1.03 | 37.1% | 44.1% |
| WEB10K | mean NDCG@5 of both | 0.3–0.6 | 855 | 46.28 | 44.44 | -1.84 | ±1.12 | 41.3% | 52.5% |
| WEB10K | mean NDCG@5 of both | 0.6–0.9 | 530 | 73.04 | 71.76 | -1.28 | ±1.24 | 43.4% | 47.5% |
| WEB10K | mean NDCG@5 of both | ≥0.9 | 58 | 95.22 | 94.92 | -0.30 | ±1.81 | 39.7% | 24.1% |
| MQ2007 | docs/query | 40–80 | 290 | 51.77 | 50.08 | -1.69 | ±2.42 | 30.7% | 37.9% |
| MQ2007 | relevant docs | 1–3 | 61 | 36.66 | 34.71 | -1.95 | ±4.93 | 21.3% | 21.3% |
| MQ2007 | relevant docs | 4–10 | 81 | 37.26 | 39.51 | +2.25 | ±4.56 | 33.3% | 39.5% |
| MQ2007 | relevant docs | 11–20 | 74 | 56.61 | 51.43 | -5.18 | ±5.31 | 36.5% | 50.0% |
| MQ2007 | relevant docs | 21–38 | 74 | 75.25 | 72.97 | -2.29 | ±4.44 | 29.7% | 37.8% |
| MQ2007 | max label | 1 | 139 | 55.44 | 53.89 | -1.55 | ±3.83 | 28.8% | 30.2% |
| MQ2007 | max label | 2 | 151 | 48.38 | 46.57 | -1.81 | ±3.04 | 32.5% | 45.0% |
| MQ2007 | docs/query vs train list size | ≤200 | 290 | 51.77 | 50.08 | -1.69 | ±2.42 | 30.7% | 37.9% |
| MQ2007 | mean NDCG@5 of both | <0.3 | 89 | 12.68 | 9.83 | -2.86 | ±3.49 | 21.3% | 36.0% |
| MQ2007 | mean NDCG@5 of both | 0.3–0.6 | 80 | 46.08 | 45.80 | -0.27 | ±5.62 | 40.0% | 45.0% |
| MQ2007 | mean NDCG@5 of both | 0.6–0.9 | 73 | 75.19 | 72.45 | -2.74 | ±5.91 | 41.1% | 47.9% |
| MQ2007 | mean NDCG@5 of both | ≥0.9 | 48 | 98.10 | 97.81 | -0.29 | ±2.13 | 16.7% | 14.6% |
| MQ2008 | docs/query | 8–15 | 57 | 70.85 | 65.58 | -5.27 | ±5.34 | 33.3% | 43.9% |
| MQ2008 | docs/query | 16–119 | 37 | 55.12 | 46.44 | -8.67 | ±9.75 | 24.3% | 62.2% |
| MQ2008 | relevant docs | 1–2 | 40 | 51.90 | 48.27 | -3.62 | ±9.57 | 30.0% | 37.5% |
| MQ2008 | relevant docs | 3–4 | 28 | 79.85 | 70.80 | -9.05 | ±6.47 | 21.4% | 64.3% |
| MQ2008 | relevant docs | 5–45 | 37 | 70.06 | 64.24 | -5.82 | ±6.21 | 37.8% | 54.1% |
| MQ2008 | max label | 1 | 42 | 61.31 | 57.11 | -4.20 | ±7.08 | 35.7% | 42.9% |
| MQ2008 | max label | 2 | 63 | 68.71 | 61.77 | -6.95 | ±6.00 | 27.0% | 55.6% |
| MQ2008 | docs/query vs train list size | ≤200 | 105 | 65.75 | 59.91 | -5.85 | ±4.57 | 30.5% | 50.5% |
| MQ2008 | mean NDCG@5 of both | 0.3–0.6 | 36 | 50.43 | 45.61 | -4.82 | ±9.19 | 25.0% | 55.6% |
| MQ2008 | mean NDCG@5 of both | 0.6–0.9 | 36 | 82.22 | 73.19 | -9.03 | ±7.90 | 33.3% | 63.9% |

