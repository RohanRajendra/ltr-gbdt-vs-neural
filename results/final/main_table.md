# Main table: test NDCG@k (skip rule), ours vs the paper

Ours: NDCG under the skip rule (queries with no relevant document left out). λMART = LightGBM
lambdarank, grid winner chosen on validation NDCG@5. DASALC rows: the config with the best mean
validation NDCG@5 over its seeds, for each noise level; the number is the mean over the seeds and
"-ens" averages the seeds' scores (the paper's DASALC-ens). Paper numbers are from TF-Ranking and
LightGBM's own NDCG, whose empty-query rules differ (see empty_rule.md).

| dataset | model | runs | NDCG@1 | NDCG@5 | NDCG@10 | NDCG@5 seed std | source |
|---|---|---|---|---|---|---|---|
| WEB30K | λMART (ours) | 1 | 51.10 | 50.04 | 51.83 |  | results/lgbm/MSLR-WEB30K_f1_g_l1000_lr0.01.json |
| WEB30K | DASALC σ=1.5 (long_h512) | 3 | 45.46 | 44.68 | 46.85 | 0.06 | results/dasalc/MSLR-WEB30K_f1_long_h512_s*.json |
| WEB30K | DASALC σ=1.5-ens | 1 | 45.59 | 45.06 | 47.25 |  | results/dasalc/MSLR-WEB30K_f1_long_h512_s*.json |
| WEB30K | DASALC σ=0 (p_h512_noise0) | 3 | 49.15 | 48.99 | 50.99 | 0.11 | results/dasalc/MSLR-WEB30K_f1_p_h512_noise0_s*.json |
| WEB30K | DASALC σ=0-ens | 1 | 50.69 | 50.10 | 52.16 |  | results/dasalc/MSLR-WEB30K_f1_p_h512_noise0_s*.json |
| WEB30K | paper: λMART |  | 50.73 | 49.66 | 51.48 |  | Qin et al. 2021, Table 3 |
| WEB30K | paper: DASALC |  | 50.95 | 50.92 | 52.88 |  | Qin et al. 2021, Table 3 |
| WEB30K | paper: DASALC-ens |  | 51.89 | 51.72 | 53.73 |  | Qin et al. 2021, Table 3 |
| WEB30K | paper: DASALC σ=0 |  | 50.19 | 50.49 | 52.47 |  | Qin et al. 2021, Table 8 |
| Yahoo | λMART (ours) | 1 | 72.94 | 75.24 | 79.35 |  | results/lgbm/yahoo-set1_f1_g_l1000_lr0.01.json |
| Yahoo | DASALC σ=1.5 (long_h512) | 3 | 68.37 | 71.52 | 76.29 | 0.21 | results/dasalc/yahoo-set1_f1_long_h512_s*.json |
| Yahoo | DASALC σ=1.5-ens | 1 | 69.16 | 72.06 | 76.68 |  | results/dasalc/yahoo-set1_f1_long_h512_s*.json |
| Yahoo | DASALC σ=0 (long_h512_noise0) | 3 | 69.30 | 72.47 | 77.15 | 0.24 | results/dasalc/yahoo-set1_f1_long_h512_noise0_s*.json |
| Yahoo | DASALC σ=0-ens | 1 | 70.44 | 73.33 | 77.83 |  | results/dasalc/yahoo-set1_f1_long_h512_noise0_s*.json |
| Yahoo | paper: λMART |  | 71.88 | 74.21 | 78.02 |  | Qin et al. 2021, Table 3 |
| Yahoo | paper: DASALC |  | 70.98 | 73.76 | 77.66 |  | Qin et al. 2021, Table 3 |
| Yahoo | paper: DASALC-ens |  | 71.24 | 74.07 | 77.97 |  | Qin et al. 2021, Table 3 |
| Istella | λMART (ours) | 1 | 74.75 | 71.16 | 76.04 |  | results/kaggle_lgbm_istella_l1000/results/lgbm/istella_f1_g_l1000_lr0.05.json |
| Istella | DASALC σ=1.5 (long_h512) | 3 | 60.85 | 57.38 | 62.17 | 0.08 | results/dasalc/istella_f1_long_h512_s*.json |
| Istella | DASALC σ=1.5-ens | 1 | 61.66 | 58.07 | 62.88 |  | results/dasalc/istella_f1_long_h512_s*.json |
| Istella | DASALC σ=0 (long_h512_noise0) | 3 | 67.05 | 65.14 | 70.80 | 0.46 | results/dasalc/istella_f1_long_h512_noise0_s*.json |
| Istella | DASALC σ=0-ens | 1 | 69.71 | 67.01 | 72.57 |  | results/dasalc/istella_f1_long_h512_noise0_s*.json |
| Istella | paper: λMART |  | 74.92 | 71.24 | 76.07 |  | Qin et al. 2021, Table 3 |
| Istella | paper: DASALC |  | 72.77 | 70.06 | 75.30 |  | Qin et al. 2021, Table 3 |
| Istella | paper: DASALC-ens |  | 74.40 | 71.32 | 76.44 |  | Qin et al. 2021, Table 3 |
| Istella-S | λMART (ours) | 1 | 72.24 | 71.93 | 78.29 |  | results/lgbm/istella-s_f1_g_l1000_lr0.05.json |
| Istella-S | DASALC σ=1.5 (long_h512) | 3 | 62.29 | 62.69 | 69.46 | 0.06 | results/dasalc/istella-s_f1_long_h512_s*.json |
| Istella-S | DASALC σ=1.5-ens | 1 | 63.24 | 63.31 | 70.02 |  | results/dasalc/istella-s_f1_long_h512_s*.json |
| Istella-S | DASALC σ=0 (p_h512_noise0) | 3 | 67.25 | 68.22 | 75.11 | 0.08 | results/dasalc/istella-s_f1_p_h512_noise0_s*.json |
| Istella-S | DASALC σ=0-ens | 1 | 69.71 | 69.93 | 76.62 |  | results/dasalc/istella-s_f1_p_h512_noise0_s*.json |
| WEB10K | λMART (ours) | 1 | 48.13 | 47.71 | 49.40 |  | results/lgbm/MSLR-WEB10K_f1_g_l200_lr0.01.json |
| WEB10K | DASALC σ=1.5 (p_h512) | 1 | 44.59 | 43.60 | 45.31 |  | results/dasalc/MSLR-WEB10K_f1_p_h512_s*.json |
| WEB10K | DASALC σ=0 (p_h512_noise0) | 1 | 46.10 | 46.38 | 48.32 |  | results/dasalc/MSLR-WEB10K_f1_p_h512_noise0_s*.json |
| MQ2007 | λMART (ours) | 1 | 51.61 | 51.77 | 54.04 |  | results/lgbm/MQ2007_f1_es_l31.json |
| MQ2007 | DASALC σ=1.5 (p_h512) | 1 | 46.44 | 47.95 | 51.08 |  | results/dasalc/MQ2007_f1_p_h512_s*.json |
| MQ2007 | DASALC σ=0 (p_h512_noise0) | 1 | 47.24 | 50.08 | 54.11 |  | results/dasalc/MQ2007_f1_p_h512_noise0_s*.json |
| MQ2008 | λMART (ours) | 1 | 51.75 | 65.75 | 70.94 |  | results/lgbm/MQ2008_f1_es_l31.json |
| MQ2008 | DASALC σ=1.5 (p_h512) | 1 | 48.57 | 63.81 | 70.05 |  | results/dasalc/MQ2008_f1_p_h512_s*.json |
| MQ2008 | DASALC σ=0 (p_h512_noise0) | 1 | 47.30 | 59.91 | 67.35 |  | results/dasalc/MQ2008_f1_p_h512_noise0_s*.json |
