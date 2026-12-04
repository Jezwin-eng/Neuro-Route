# Results on the test split

Cost is a token-based proxy, not money. Cached runs reuse the originally measured latency of every call; only `neuroroute_live` was run uncached in shuffled order and includes real model-swap time.

| system | accuracy [95% CI] | latency ms [95% CI] | cost | easy | moderate | reasoning | highrisk |
|---|---|---|---|---|---|---|---|
| neuroroute | 93.5% [84.8, 100.0] | 2030 [1539, 2567] | 464 | 100% | 85% | 100% | 90% |
| neuroroute_live | 93.5% [84.8, 100.0] | 2551 [1923, 3226] | 520 | 100% | 85% | 100% | 90% |
| neuroroute_noesc | 93.5% [84.8, 100.0] | 1966 [1466, 2505] | 446 | 100% | 85% | 100% | 90% |
| neuroroute_live_noesc | 93.5% [84.8, 100.0] | 1990 [1408, 2621] | 438 | 100% | 85% | 100% | 90% |
| neuroroute_abl-no-small | 93.5% [84.8, 100.0] | 2120 [1638, 2655] | 502 | 100% | 85% | 100% | 90% |
| neuroroute_abl-moderate-large | 93.5% [84.8, 100.0] | 2291 [1789, 2839] | 541 | 100% | 85% | 100% | 90% |
| neuroroute_abl-rules-only-gate | 91.3% [82.6, 97.8] | 2648 [2019, 3348] | 638 | 100% | 85% | 100% | 80% |
| neuroroute_abl-verify-risk | 93.5% [84.8, 100.0] | 2692 [2038, 3396] | 610 | 100% | 85% | 100% | 90% |
| always-small | 54.3% [41.3, 69.6] | 1491 [1144, 1825] | 114 | 100% | 15% | 69% | 40% |
| always-medium | 76.1% [63.0, 87.0] | 2446 [2005, 2917] | 536 | 100% | 23% | 100% | 90% |
| rag-medium | 87.0% [76.1, 95.7] | 3552 [2523, 4748] | 632 | 100% | 85% | 85% | 80% |
| rag-large | 91.3% [82.6, 97.8] | 3654 [2991, 4320] | 1008 | 100% | 85% | 100% | 80% |
| rag-small | 65.2% [50.0, 78.3] | 3761 [3365, 4161] | 206 | 100% | 46% | 62% | 60% |
| always-large | 80.4% [67.4, 91.3] | 3898 [3305, 4434] | 735 | 100% | 38% | 100% | 90% |
| full | 91.3% [82.6, 97.8] | 6808 [6167, 7436] | 2001 | 100% | 85% | 100% | 80% |

n = 46 queries shared by all systems listed.

Left out because they do not cover every query: calc-medium (13/46), calc-small (13/46).

## Paired differences: neuroroute minus each system (same queries)

| neuroroute minus | accuracy diff, points [95% CI] | latency diff ms [95% CI] | cost diff [95% CI] |
|---|---|---|---|
| always-large | +13.0 [+2.2, +23.9] | -1868 [-2302, -1419] | -271 [-353, -177] |
| always-medium | +17.4 [+6.5, +30.4] | -416 [-649, -192] | -72 [-125, -14] |
| always-small | +39.1 [+26.1, +52.2] | +540 [+268, +846] | +350 [+260, +447] |
| full | +2.2 [+0.0, +6.5] | -4778 [-5224, -4333] | -1537 [-1647, -1427] |
| neuroroute_abl-moderate-large | +0.0 [+0.0, +0.0] | -261 [-587, -51] | -77 [-146, -23] |
| neuroroute_abl-no-small | +0.0 [+0.0, +0.0] | -90 [-192, -14] | -38 [-75, -10] |
| neuroroute_abl-rules-only-gate | +2.2 [+0.0, +6.5] | -618 [-1238, -131] | -174 [-341, -48] |
| neuroroute_abl-verify-risk | +0.0 [+0.0, +0.0] | -662 [-1155, -266] | -146 [-243, -61] |
| neuroroute_live | +0.0 [+0.0, +0.0] | -521 [-911, -197] | -56 [-111, -10] |
| neuroroute_live_noesc | +0.0 [+0.0, +0.0] | +40 [-140, +261] | +26 [+0, +69] |
| neuroroute_noesc | +0.0 [+0.0, +0.0] | +64 [+0, +190] | +18 [+0, +55] |
| rag-large | +2.2 [+0.0, +6.5] | -1624 [-2068, -1178] | -544 [-638, -444] |
| rag-medium | +6.5 [+0.0, +15.2] | -1522 [-2428, -803] | -168 [-277, -74] |
| rag-small | +28.3 [+15.2, +41.3] | -1731 [-2121, -1269] | +258 [+161, +359] |

## Traffic of the routed system (neuroroute)

- gate accuracy 44/46
- plans chosen: {'generate(small)': 9, 'generate(medium)': 25, 'retrieve -> generate(medium)': 12}
- stop reasons: {'confidence_passed': 45, 'top_of_ladder': 1}
- queries that escalated: 1/46
