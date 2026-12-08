# Crossover: dataset traits vs the λMART − DASALC gap (NDCG@5)

Gap = our λMART minus DASALC (mean over seeds) at test NDCG@5, skip rule. "Best DASALC (test)"
names the noise level with the higher test mean here, so this column is descriptive only; the
main table's choice is by validation. A negative gap would mean DASALC wins.

| dataset | features | train queries | test queries | docs/query (test) | median relevant docs/query | empty queries | label distribution (test docs) | best DASALC (test) | λMART − DASALC | λMART − DASALC-ens |
|---|---|---|---|---|---|---|---|---|---|---|
| WEB30K | 136 | 18919 | 6306 | 120 | 50 | 3.0% | 0:51% 1:33% 2:13% 3:2% 4:1% | DASALC σ=0 | +1.05 | -0.06 |
| Yahoo | 700 | 19944 | 6983 | 24 | 13 | 3.6% | 0:26% 1:36% 2:29% 3:8% 4:2% | DASALC σ=0 | +2.76 | +1.91 |
| Istella | 220 | 20845 | 9799 | 319 | 12 | 0.1% | 0:96% 1:1% 2:1% 3:1% 4:1% | DASALC σ=0 | +6.02 | +4.16 |
| Istella-S | 220 | 19245 | 6562 | 104 | 12 | 0.5% | 0:89% 1:3% 2:4% 3:3% 4:2% | DASALC σ=0 | +3.71 | +2.00 |
| WEB10K | 136 | 6000 | 2000 | 121 | 50 | 3.6% | 0:52% 1:32% 2:13% 3:2% 4:1% | DASALC σ=0 | +1.34 |  |
| MQ2007 | 46 | 1017 | 336 | 41 | 8 | 13.7% | 0:72% 1:21% 2:7% | DASALC σ=0 | +1.69 |  |
| MQ2008 | 46 | 471 | 156 | 18 | 2 | 32.7% | 0:81% 1:13% 2:6% | DASALC σ=1.5 | +1.94 |  |
