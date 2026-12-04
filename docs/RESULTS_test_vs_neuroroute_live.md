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

## Paired differences: neuroroute_live minus each system (same queries)

| neuroroute_live minus | accuracy diff, points [95% CI] | latency diff ms [95% CI] | cost diff [95% CI] |
|---|---|---|---|
| always-large | +13.0 [+2.2, +23.9] | -1348 [-1930, -714] | -215 [-315, -95] |
| always-medium | +17.4 [+6.5, +30.4] | +104 [-338, +565] | -17 [-97, +71] |
| always-small | +39.1 [+26.1, +52.2] | +1060 [+606, +1548] | +405 [+298, +518] |
| full | +2.2 [+0.0, +6.5] | -4257 [-4778, -3694] | -1482 [-1604, -1352] |
| neuroroute | +0.0 [+0.0, +0.0] | +521 [+197, +911] | +56 [+10, +111] |
| neuroroute_abl-moderate-large | +0.0 [+0.0, +0.0] | +260 [-223, +722] | -21 [-109, +61] |
| neuroroute_abl-no-small | +0.0 [+0.0, +0.0] | +431 [+52, +838] | +17 [-51, +84] |
| neuroroute_abl-rules-only-gate | +2.2 [+0.0, +6.5] | -98 [-732, +384] | -118 [-287, +13] |
| neuroroute_abl-verify-risk | +0.0 [+0.0, +0.0] | -142 [-771, +448] | -90 [-206, +18] |
| neuroroute_live_noesc | +0.0 [+0.0, +0.0] | +561 [+215, +988] | +82 [+19, +164] |
| neuroroute_noesc | +0.0 [+0.0, +0.0] | +584 [+216, +1016] | +74 [+10, +158] |
| rag-large | +2.2 [+0.0, +6.5] | -1104 [-1653, -532] | -488 [-601, -363] |
| rag-medium | +6.5 [+0.0, +15.2] | -1001 [-1899, -219] | -112 [-230, +5] |
| rag-small | +28.3 [+15.2, +41.3] | -1211 [-1740, -630] | +313 [+200, +433] |

## Traffic of the routed system (neuroroute_live)

- gate accuracy 44/46
- plans chosen: {'generate(small)': 9, 'generate(medium)': 25, 'retrieve -> generate(medium)': 12}
- stop reasons: {'confidence_passed': 45, 'top_of_ladder': 1}
- queries that escalated: 1/46
