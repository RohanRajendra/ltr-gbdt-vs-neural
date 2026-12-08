# Facts sheet

Every number the report may use, with the file it comes from. Written by `scripts/analyze.py`; do not edit by hand.

| claim | value | source |
|---|---|---|
| WEB30K λMART config chosen on vali | g_l1000_lr0.01, 1000 trees, vali NDCG@5 49.58 | `results/lgbm/MSLR-WEB30K_f1_g_l1000_lr0.01.json` |
| WEB30K DASALC σ=0 config chosen on vali | p_h512_noise0, mean vali NDCG@5 50.52 over 3 seed(s) | `results/dasalc/MSLR-WEB30K_f1_p_h512_noise0_s*.json` |
| WEB30K DASALC σ=1.5 config chosen on vali | long_h512, mean vali NDCG@5 46.62 over 3 seed(s) | `results/dasalc/MSLR-WEB30K_f1_long_h512_s*.json` |
| Yahoo λMART config chosen on vali | g_l1000_lr0.01, 1000 trees, vali NDCG@5 74.29 | `results/lgbm/yahoo-set1_f1_g_l1000_lr0.01.json` |
| Yahoo DASALC σ=0 config chosen on vali | long_h512_noise0, mean vali NDCG@5 72.88 over 3 seed(s) | `results/dasalc/yahoo-set1_f1_long_h512_noise0_s*.json` |
| Yahoo DASALC σ=1.5 config chosen on vali | long_h512, mean vali NDCG@5 72.19 over 3 seed(s) | `results/dasalc/yahoo-set1_f1_long_h512_s*.json` |
| Istella λMART config chosen on vali | g_l1000_lr0.05, 1000 trees, vali NDCG@5 71.62 | `results/kaggle_lgbm_istella_l1000/results/lgbm/istella_f1_g_l1000_lr0.05.json` |
| Istella DASALC σ=0 config chosen on vali | long_h512_noise0, mean vali NDCG@5 66.21 over 3 seed(s) | `results/dasalc/istella_f1_long_h512_noise0_s*.json` |
| Istella DASALC σ=1.5 config chosen on vali | long_h512, mean vali NDCG@5 58.18 over 3 seed(s) | `results/dasalc/istella_f1_long_h512_s*.json` |
| Istella-S λMART config chosen on vali | g_l1000_lr0.05, 1000 trees, vali NDCG@5 73.51 | `results/lgbm/istella-s_f1_g_l1000_lr0.05.json` |
| Istella-S DASALC σ=0 config chosen on vali | p_h512_noise0, mean vali NDCG@5 69.39 over 3 seed(s) | `results/dasalc/istella-s_f1_p_h512_noise0_s*.json` |
| Istella-S DASALC σ=1.5 config chosen on vali | long_h512, mean vali NDCG@5 63.55 over 3 seed(s) | `results/dasalc/istella-s_f1_long_h512_s*.json` |
| WEB10K λMART config chosen on vali | g_l200_lr0.01, 1000 trees, vali NDCG@5 47.88 | `results/lgbm/MSLR-WEB10K_f1_g_l200_lr0.01.json` |
| WEB10K DASALC σ=0 config chosen on vali | p_h512_noise0, mean vali NDCG@5 48.70 over 1 seed(s) | `results/dasalc/MSLR-WEB10K_f1_p_h512_noise0_s*.json` |
| WEB10K DASALC σ=1.5 config chosen on vali | p_h512, mean vali NDCG@5 45.47 over 1 seed(s) | `results/dasalc/MSLR-WEB10K_f1_p_h512_s*.json` |
| MQ2007 λMART config chosen on vali | es_l31, 39 trees, vali NDCG@5 nan | `results/lgbm/MQ2007_f1_es_l31.json` |
| MQ2007 DASALC σ=0 config chosen on vali | p_h512_noise0, mean vali NDCG@5 56.13 over 1 seed(s) | `results/dasalc/MQ2007_f1_p_h512_noise0_s*.json` |
| MQ2007 DASALC σ=1.5 config chosen on vali | p_h512, mean vali NDCG@5 54.60 over 1 seed(s) | `results/dasalc/MQ2007_f1_p_h512_s*.json` |
| MQ2008 λMART config chosen on vali | es_l31, 9 trees, vali NDCG@5 nan | `results/lgbm/MQ2008_f1_es_l31.json` |
| MQ2008 DASALC σ=0 config chosen on vali | p_h512_noise0, mean vali NDCG@5 74.58 over 1 seed(s) | `results/dasalc/MQ2008_f1_p_h512_noise0_s*.json` |
| MQ2008 DASALC σ=1.5 config chosen on vali | p_h512, mean vali NDCG@5 73.42 over 1 seed(s) | `results/dasalc/MQ2008_f1_p_h512_s*.json` |
| WEB30K λMART (ours) test NDCG@5 (skip, mean of 1 run(s)) | 50.04 | `results/lgbm/MSLR-WEB30K_f1_g_l1000_lr0.01.json` |
| WEB30K DASALC σ=1.5 (long_h512) test NDCG@5 (skip, mean of 3 run(s)) | 44.68 ± 0.06 | `results/dasalc/MSLR-WEB30K_f1_long_h512_s*.json` |
| WEB30K DASALC σ=1.5-ens test NDCG@5 (skip, mean of 1 run(s)) | 45.06 | `results/dasalc/MSLR-WEB30K_f1_long_h512_s*.json` |
| WEB30K DASALC σ=0 (p_h512_noise0) test NDCG@5 (skip, mean of 3 run(s)) | 48.99 ± 0.11 | `results/dasalc/MSLR-WEB30K_f1_p_h512_noise0_s*.json` |
| WEB30K DASALC σ=0-ens test NDCG@5 (skip, mean of 1 run(s)) | 50.10 | `results/dasalc/MSLR-WEB30K_f1_p_h512_noise0_s*.json` |
| Yahoo λMART (ours) test NDCG@5 (skip, mean of 1 run(s)) | 75.24 | `results/lgbm/yahoo-set1_f1_g_l1000_lr0.01.json` |
| Yahoo DASALC σ=1.5 (long_h512) test NDCG@5 (skip, mean of 3 run(s)) | 71.52 ± 0.21 | `results/dasalc/yahoo-set1_f1_long_h512_s*.json` |
| Yahoo DASALC σ=1.5-ens test NDCG@5 (skip, mean of 1 run(s)) | 72.06 | `results/dasalc/yahoo-set1_f1_long_h512_s*.json` |
| Yahoo DASALC σ=0 (long_h512_noise0) test NDCG@5 (skip, mean of 3 run(s)) | 72.47 ± 0.24 | `results/dasalc/yahoo-set1_f1_long_h512_noise0_s*.json` |
| Yahoo DASALC σ=0-ens test NDCG@5 (skip, mean of 1 run(s)) | 73.33 | `results/dasalc/yahoo-set1_f1_long_h512_noise0_s*.json` |
| Istella λMART (ours) test NDCG@5 (skip, mean of 1 run(s)) | 71.16 | `results/kaggle_lgbm_istella_l1000/results/lgbm/istella_f1_g_l1000_lr0.05.json` |
| Istella DASALC σ=1.5 (long_h512) test NDCG@5 (skip, mean of 3 run(s)) | 57.38 ± 0.08 | `results/dasalc/istella_f1_long_h512_s*.json` |
| Istella DASALC σ=1.5-ens test NDCG@5 (skip, mean of 1 run(s)) | 58.07 | `results/dasalc/istella_f1_long_h512_s*.json` |
| Istella DASALC σ=0 (long_h512_noise0) test NDCG@5 (skip, mean of 3 run(s)) | 65.14 ± 0.46 | `results/dasalc/istella_f1_long_h512_noise0_s*.json` |
| Istella DASALC σ=0-ens test NDCG@5 (skip, mean of 1 run(s)) | 67.01 | `results/dasalc/istella_f1_long_h512_noise0_s*.json` |
| Istella-S λMART (ours) test NDCG@5 (skip, mean of 1 run(s)) | 71.93 | `results/lgbm/istella-s_f1_g_l1000_lr0.05.json` |
| Istella-S DASALC σ=1.5 (long_h512) test NDCG@5 (skip, mean of 3 run(s)) | 62.69 ± 0.06 | `results/dasalc/istella-s_f1_long_h512_s*.json` |
| Istella-S DASALC σ=1.5-ens test NDCG@5 (skip, mean of 1 run(s)) | 63.31 | `results/dasalc/istella-s_f1_long_h512_s*.json` |
| Istella-S DASALC σ=0 (p_h512_noise0) test NDCG@5 (skip, mean of 3 run(s)) | 68.22 ± 0.08 | `results/dasalc/istella-s_f1_p_h512_noise0_s*.json` |
| Istella-S DASALC σ=0-ens test NDCG@5 (skip, mean of 1 run(s)) | 69.93 | `results/dasalc/istella-s_f1_p_h512_noise0_s*.json` |
| WEB10K λMART (ours) test NDCG@5 (skip, mean of 1 run(s)) | 47.71 | `results/lgbm/MSLR-WEB10K_f1_g_l200_lr0.01.json` |
| WEB10K DASALC σ=1.5 (p_h512) test NDCG@5 (skip, mean of 1 run(s)) | 43.60 | `results/dasalc/MSLR-WEB10K_f1_p_h512_s*.json` |
| WEB10K DASALC σ=0 (p_h512_noise0) test NDCG@5 (skip, mean of 1 run(s)) | 46.38 | `results/dasalc/MSLR-WEB10K_f1_p_h512_noise0_s*.json` |
| MQ2007 λMART (ours) test NDCG@5 (skip, mean of 1 run(s)) | 51.77 | `results/lgbm/MQ2007_f1_es_l31.json` |
| MQ2007 DASALC σ=1.5 (p_h512) test NDCG@5 (skip, mean of 1 run(s)) | 47.95 | `results/dasalc/MQ2007_f1_p_h512_s*.json` |
| MQ2007 DASALC σ=0 (p_h512_noise0) test NDCG@5 (skip, mean of 1 run(s)) | 50.08 | `results/dasalc/MQ2007_f1_p_h512_noise0_s*.json` |
| MQ2008 λMART (ours) test NDCG@5 (skip, mean of 1 run(s)) | 65.75 | `results/lgbm/MQ2008_f1_es_l31.json` |
| MQ2008 DASALC σ=1.5 (p_h512) test NDCG@5 (skip, mean of 1 run(s)) | 63.81 | `results/dasalc/MQ2008_f1_p_h512_s*.json` |
| MQ2008 DASALC σ=0 (p_h512_noise0) test NDCG@5 (skip, mean of 1 run(s)) | 59.91 | `results/dasalc/MQ2008_f1_p_h512_noise0_s*.json` |
| WEB30K test queries with no relevant document | 189 of 6306 (3.00%) | `results/final/empty_rule.md` |
| Yahoo test queries with no relevant document | 248 of 6983 (3.55%) | `results/final/empty_rule.md` |
| Istella test queries with no relevant document | 14 of 9799 (0.14%) | `results/final/empty_rule.md` |
| Istella-S test queries with no relevant document | 34 of 6562 (0.52%) | `results/final/empty_rule.md` |
| WEB10K test queries with no relevant document | 72 of 2000 (3.60%) | `results/final/empty_rule.md` |
| MQ2007 test queries with no relevant document | 46 of 336 (13.69%) | `results/final/empty_rule.md` |
| MQ2008 test queries with no relevant document | 51 of 156 (32.69%) | `results/final/empty_rule.md` |
| WEB30K our λMART minus paper λMART, NDCG@5, rule one | +1.88 | `results/final/empty_rule.md` |
| WEB30K our λMART minus paper λMART, NDCG@5, rule zero | -1.12 | `results/final/empty_rule.md` |
| WEB30K our λMART minus paper λMART, NDCG@5, rule skip | +0.38 | `results/final/empty_rule.md` |
| Yahoo our λMART minus paper λMART, NDCG@5, rule one | +1.91 | `results/final/empty_rule.md` |
| Yahoo our λMART minus paper λMART, NDCG@5, rule zero | -1.65 | `results/final/empty_rule.md` |
| Yahoo our λMART minus paper λMART, NDCG@5, rule skip | +1.03 | `results/final/empty_rule.md` |
| Istella our λMART minus paper λMART, NDCG@5, rule one | -0.03 | `results/final/empty_rule.md` |
| Istella our λMART minus paper λMART, NDCG@5, rule zero | -0.18 | `results/final/empty_rule.md` |
| Istella our λMART minus paper λMART, NDCG@5, rule skip | -0.08 | `results/final/empty_rule.md` |
| Rule under which WEB30K's λMART gap to the paper matches Istella's | skip | `results/final/empty_rule.md` |
| WEB30K λMART − DASALC σ=1.5, NDCG@5 (mean over seeds); largest p over seeds | +5.36; p ≤ 1.1e-98 | `results/final/significance.md` |
| WEB30K λMART − DASALC σ=1.5-ens, NDCG@5; p | +4.98; p = 4.1e-91 | `results/final/significance.md` |
| WEB30K λMART − DASALC σ=0, NDCG@5 (mean over seeds); largest p over seeds | +1.05; p ≤ 1.4e-05 | `results/final/significance.md` |
| WEB30K λMART − DASALC σ=0-ens, NDCG@5; p | -0.06; p = 7.6e-01 | `results/final/significance.md` |
| Yahoo λMART − DASALC σ=1.5, NDCG@5 (mean over seeds); largest p over seeds | +3.72; p ≤ 1.7e-65 | `results/final/significance.md` |
| Yahoo λMART − DASALC σ=1.5-ens, NDCG@5; p | +3.18; p = 2.5e-57 | `results/final/significance.md` |
| Yahoo λMART − DASALC σ=0, NDCG@5 (mean over seeds); largest p over seeds | +2.76; p ≤ 4.6e-40 | `results/final/significance.md` |
| Yahoo λMART − DASALC σ=0-ens, NDCG@5; p | +1.91; p = 4.4e-26 | `results/final/significance.md` |
| Istella λMART − DASALC σ=1.5, NDCG@5 (mean over seeds); largest p over seeds | +13.78; p ≤ 0.0e+00 | `results/final/significance.md` |
| Istella λMART − DASALC σ=1.5-ens, NDCG@5; p | +13.09; p = 0.0e+00 | `results/final/significance.md` |
| Istella λMART − DASALC σ=0, NDCG@5 (mean over seeds); largest p over seeds | +6.02; p ≤ 1.6e-225 | `results/final/significance.md` |
| Istella λMART − DASALC σ=0-ens, NDCG@5; p | +4.16; p = 2.8e-156 | `results/final/significance.md` |
| Istella-S λMART − DASALC σ=1.5, NDCG@5 (mean over seeds); largest p over seeds | +9.24; p ≤ 4.4e-304 | `results/final/significance.md` |
| Istella-S λMART − DASALC σ=1.5-ens, NDCG@5; p | +8.62; p = 1.5e-281 | `results/final/significance.md` |
| Istella-S λMART − DASALC σ=0, NDCG@5 (mean over seeds); largest p over seeds | +3.71; p ≤ 5.1e-76 | `results/final/significance.md` |
| Istella-S λMART − DASALC σ=0-ens, NDCG@5; p | +2.00; p = 3.0e-29 | `results/final/significance.md` |
| WEB10K λMART − DASALC σ=1.5, NDCG@5 (mean over seeds); largest p over seeds | +4.11; p ≤ 4.9e-22 | `results/final/significance.md` |
| WEB10K λMART − DASALC σ=0, NDCG@5 (mean over seeds); largest p over seeds | +1.34; p ≤ 7.4e-05 | `results/final/significance.md` |
| MQ2007 λMART − DASALC σ=1.5, NDCG@5 (mean over seeds); largest p over seeds | +3.82; p ≤ 2.7e-03 | `results/final/significance.md` |
| MQ2007 λMART − DASALC σ=0, NDCG@5 (mean over seeds); largest p over seeds | +1.69; p ≤ 1.7e-01 | `results/final/significance.md` |
| MQ2008 λMART − DASALC σ=1.5, NDCG@5 (mean over seeds); largest p over seeds | +1.94; p ≤ 3.6e-01 | `results/final/significance.md` |
| MQ2008 λMART − DASALC σ=0, NDCG@5 (mean over seeds); largest p over seeds | +5.85; p ≤ 1.4e-02 | `results/final/significance.md` |
| WEB30K gap λMART − best DASALC (NDCG@5 points) | +1.05 | `results/final/crossover.md` |
| WEB30K train / test queries, ours vs paper Table 1 | 18919 / 6306 vs 18919 / 6306 | `results/final/crossover.md` |
| Yahoo gap λMART − best DASALC (NDCG@5 points) | +2.76 | `results/final/crossover.md` |
| Yahoo train / test queries, ours vs paper Table 1 | 19944 / 6983 vs 19944 / 6983 | `results/final/crossover.md` |
| Istella gap λMART − best DASALC (NDCG@5 points) | +6.02 | `results/final/crossover.md` |
| Istella train / test queries, ours vs paper Table 1 | 20845 / 9799 vs 20901 / 9799 | `results/final/crossover.md` |
| Istella-S gap λMART − best DASALC (NDCG@5 points) | +3.71 | `results/final/crossover.md` |
| WEB10K gap λMART − best DASALC (NDCG@5 points) | +1.34 | `results/final/crossover.md` |
| MQ2007 gap λMART − best DASALC (NDCG@5 points) | +1.69 | `results/final/crossover.md` |
| MQ2008 gap λMART − best DASALC (NDCG@5 points) | +1.94 | `results/final/crossover.md` |
| WEB30K share of test queries where DASALC_p_h512_noise0-ens beats λMART / ties / loses (NDCG@5) | 45.3% / 11.4% / 43.3% | `results/final/per_query.md` |
| WEB30K 50/50 blend of λMART and DASALC_p_h512_noise0-ens, NDCG@5; gain over λMART; p | 51.12; +1.08; p = 1.3e-21 | `results/final/per_query.md` |
| Yahoo share of test queries where DASALC_long_h512_noise0-ens beats λMART / ties / loses (NDCG@5) | 32.6% / 23.8% / 43.6% | `results/final/per_query.md` |
| Yahoo 50/50 blend of λMART and DASALC_long_h512_noise0-ens, NDCG@5; gain over λMART; p | 75.45; +0.22; p = 3.0e-02 | `results/final/per_query.md` |
| Istella share of test queries where DASALC_long_h512_noise0-ens beats λMART / ties / loses (NDCG@5) | 35.6% / 7.4% / 57.0% | `results/final/per_query.md` |
| Istella 50/50 blend of λMART and DASALC_long_h512_noise0-ens, NDCG@5; gain over λMART; p | 71.29; +0.13; p = 2.2e-02 | `results/final/per_query.md` |
| Istella-S share of test queries where DASALC_p_h512_noise0-ens beats λMART / ties / loses (NDCG@5) | 40.2% / 8.8% / 51.0% | `results/final/per_query.md` |
| Istella-S 50/50 blend of λMART and DASALC_p_h512_noise0-ens, NDCG@5; gain over λMART; p | 72.26; +0.33; p = 3.5e-09 | `results/final/per_query.md` |
| WEB10K share of test queries where DASALC_p_h512_noise0 beats λMART / ties / loses (NDCG@5) | 40.8% / 11.0% / 48.2% | `results/final/per_query.md` |
| WEB10K 50/50 blend of λMART and DASALC_p_h512_noise0, NDCG@5; gain over λMART; p | 48.00; +0.28; p = 1.9e-01 | `results/final/per_query.md` |
| MQ2007 share of test queries where DASALC_p_h512_noise0 beats λMART / ties / loses (NDCG@5) | 30.7% / 31.4% / 37.9% | `results/final/per_query.md` |
| MQ2007 50/50 blend of λMART and DASALC_p_h512_noise0, NDCG@5; gain over λMART; p | 52.44; +0.67; p = 2.8e-01 | `results/final/per_query.md` |
| MQ2008 share of test queries where DASALC_p_h512_noise0 beats λMART / ties / loses (NDCG@5) | 30.5% / 19.0% / 50.5% | `results/final/per_query.md` |
| MQ2008 50/50 blend of λMART and DASALC_p_h512_noise0, NDCG@5; gain over λMART; p | 65.68; -0.07; p = 9.5e-01 | `results/final/per_query.md` |
| WEB30K λMART trained on 10% of the queries (1892), test NDCG@5 | 45.52 | `results/lgbm/MSLR-WEB30K_f1_frac0.1_s0.json` |
| WEB30K λMART trained on 30% of the queries (5676), test NDCG@5 | 48.17 | `results/lgbm/MSLR-WEB30K_f1_frac0.3_s0.json` |
| WEB30K λMART trained on 100% of the queries (18919), test NDCG@5 | 50.04 | `results/lgbm/MSLR-WEB30K_f1_g_l1000_lr0.01.json` |
| WEB30K DASALC σ=0 trained on 10% of the queries (1892), test NDCG@5 | 44.99 | `results/dasalc/MSLR-WEB30K_f1_p_best_frac0.1_s0.json` |
| WEB30K DASALC σ=0 trained on 30% of the queries (5676), test NDCG@5 | 46.92 | `results/dasalc/MSLR-WEB30K_f1_p_best_frac0.3_s0.json` |
| WEB30K DASALC σ=0 trained on 100% of the queries (18919), test NDCG@5 | 48.91 | `results/dasalc/MSLR-WEB30K_f1_p_h512_noise0_s0.json` |
| WEB30K whole-list minus 200-cut DASALC σ=0 ensemble, NDCG@5, all queries; p | +0.31; p = 1.2e-02 | `results/final/list_size.md` |
| WEB30K whole-list minus 200-cut DASALC σ=0 ensemble, NDCG@5, ≤200 docs; p | +0.17; p = 2.0e-01 | `results/final/list_size.md` |
| WEB30K whole-list minus 200-cut DASALC σ=0 ensemble, NDCG@5, >200 docs; p | +1.54; p = 6.3e-05 | `results/final/list_size.md` |
| WEB30K λMART CPU latency, ms per query (1 thread) | 56.84 | `results/final/latency.md` |
| WEB30K DASALC_p_h512_noise0 CPU latency, ms per query (1 thread) | 1.76 | `results/final/latency.md` |
| WEB30K λMART latency / DASALC latency | 32.2x | `results/final/latency.md` |
| WEB30K λMART cut to 300 trees: ms per query; test NDCG@5 | 11.89; 48.39 | `results/final/latency.md` |
