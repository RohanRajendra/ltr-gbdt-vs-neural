# Latency: scoring WEB30K test queries on the laptop CPU

Apple M4 laptop, CPU only, one thread, one query at a time (6306 test queries, mean
120 docs per query); DASALC time includes the log1p transform. Same machine, run
back to back, each model in its own process. Each model's scores were checked against its stored test
NDCG@5 (λMART 50.04, DASALC 48.91) before the timing was accepted.

| model | size | ms per query | test NDCG@5 | model file |
|---|---|---|---|---|
| λMART (chosen) | 1000 trees, 1000 leaves | 55.90 | 50.04 | results/lgbm/MSLR-WEB30K_f1_g_l1000_lr0.01.lgb.txt |
| λMART, first 300 trees | 300 trees, 1000 leaves | 11.00 | 48.39 | results/lgbm/MSLR-WEB30K_f1_g_l1000_lr0.01.lgb.txt |
| DASALC_p_h512_noise0 (seed 0) | 1.00 M parameters | 1.53 | 48.91 | results/dasalc/MSLR-WEB30K_f1_p_h512_noise0_s0.pt |
