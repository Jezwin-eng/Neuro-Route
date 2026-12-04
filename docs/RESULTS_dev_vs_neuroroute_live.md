# Results on the dev split

Cost is a token-based proxy, not money. Cached runs reuse the originally measured latency of every call; only `neuroroute_live` was run uncached in shuffled order and includes real model-swap time.

| system | accuracy [95% CI] | latency ms [95% CI] | cost | easy | moderate | reasoning | highrisk |
|---|---|---|---|---|---|---|---|
| neuroroute | 97.7% [93.2, 100.0] | 1482 [1155, 1843] | 359 | 100% | 92% | 100% | 100% |
| neuroroute_live | 97.7% [93.2, 100.0] | 1970 [1507, 2480] | 421 | 100% | 92% | 100% | 100% |
| neuroroute_noesc | 95.5% [88.6, 100.0] | 1455 [1125, 1825] | 348 | 100% | 83% | 100% | 100% |
| neuroroute_abl-no-small | 97.7% [93.2, 100.0] | 1630 [1295, 1981] | 400 | 100% | 92% | 100% | 100% |
| neuroroute_live_noesc | 95.5% [88.6, 100.0] | 1636 [1229, 2066] | 368 | 100% | 83% | 100% | 100% |
| neuroroute_abl-rules-only-gate | 97.7% [93.2, 100.0] | 1804 [1383, 2296] | 444 | 100% | 92% | 100% | 100% |
| neuroroute_abl-moderate-large | 97.7% [93.2, 100.0] | 1818 [1411, 2269] | 447 | 100% | 92% | 100% | 100% |
| neuroroute_abl-verify-risk | 97.7% [93.2, 100.0] | 2185 [1624, 2804] | 511 | 100% | 92% | 100% | 100% |
| always-small | 65.9% [52.3, 79.5] | 1277 [965, 1620] | 99 | 100% | 8% | 83% | 80% |
| always-medium | 79.5% [68.2, 90.9] | 1940 [1625, 2260] | 431 | 100% | 25% | 100% | 100% |
| rag-medium | 95.5% [88.6, 100.0] | 2650 [2063, 3279] | 530 | 100% | 83% | 100% | 100% |
| rag-large | 97.7% [93.2, 100.0] | 3557 [2900, 4229] | 976 | 100% | 92% | 100% | 100% |
| rag-small | 84.1% [72.7, 93.2] | 3648 [3316, 3999] | 202 | 100% | 83% | 83% | 70% |
| always-large | 75.0% [61.4, 86.4] | 3716 [3168, 4308] | 698 | 100% | 17% | 100% | 90% |
| full | 97.7% [93.2, 100.0] | 6646 [6008, 7327] | 1940 | 100% | 92% | 100% | 100% |

n = 44 queries shared by all systems listed.

Left out because they do not cover every query: calc-medium (12/44), calc-small (12/44).

## Paired differences: neuroroute_live minus each system (same queries)

| neuroroute_live minus | accuracy diff, points [95% CI] | latency diff ms [95% CI] | cost diff [95% CI] |
|---|---|---|---|
| always-large | +22.7 [+11.4, +36.4] | -1745 [-2323, -1082] | -277 [-386, -144] |
| always-medium | +18.2 [+9.1, +29.5] | +30 [-399, +494] | -10 [-96, +96] |
| always-small | +31.8 [+18.2, +45.5] | +693 [+340, +1124] | +322 [+236, +423] |
| full | +0.0 [+0.0, +0.0] | -4675 [-5153, -4119] | -1519 [-1645, -1388] |
| neuroroute | +0.0 [+0.0, +0.0] | +488 [+198, +853] | +62 [+7, +134] |
| neuroroute_abl-moderate-large | +0.0 [+0.0, +0.0] | +152 [-167, +540] | -26 [-85, +52] |
| neuroroute_abl-no-small | +0.0 [+0.0, +0.0] | +340 [-26, +738] | +21 [-53, +101] |
| neuroroute_abl-rules-only-gate | +0.0 [+0.0, +0.0] | +166 [-424, +686] | -22 [-157, +91] |
| neuroroute_abl-verify-risk | +0.0 [+0.0, +0.0] | -214 [-812, +362] | -90 [-212, +27] |
| neuroroute_live_noesc | +2.3 [+0.0, +6.8] | +335 [+23, +764] | +54 [-5, +143] |
| neuroroute_noesc | +2.3 [+0.0, +6.8] | +515 [+200, +924] | +73 [+7, +164] |
| rag-large | +0.0 [+0.0, +0.0] | -1586 [-2081, -1034] | -555 [-663, -431] |
| rag-medium | +2.3 [+0.0, +6.8] | -680 [-1181, -111] | -109 [-204, +3] |
| rag-small | +13.6 [+4.5, +25.0] | -1677 [-2029, -1277] | +219 [+130, +322] |

## Traffic of the routed system (neuroroute_live)

- gate accuracy 42/44
- plans chosen: {'generate(small)': 8, 'generate(medium)': 24, 'retrieve -> generate(medium)': 12}
- stop reasons: {'confidence_passed': 44}
- queries that escalated: 1/44
