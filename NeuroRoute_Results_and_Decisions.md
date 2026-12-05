# NeuroRoute: results and decisions (as of Fri 4 Dec 2026, system frozen, test run once)

## Final system (as built)
Tier-1 gate (modality, risk regex, math regex, one query embedding: risk-exemplar sim, easy-exemplar sim, retrieval sim) -> deterministic plan compiler (router.yaml) -> sequential executor -> confidence check -> escalation ladder small -> medium -> large.
Buckets: easy (small), moderate (retrieve k=3 + medium), reasoning / highrisk / general (medium). Large is an escalation target only. No Tier-2 LLM planner (cut). Calculator and verifier implemented but off by default.
Gate thresholds (dev-calibrated): retrieval 0.33, risk 0.37, easy 0.46, math 3. Confidence bars: easy .5, moderate .6, reasoning .5, highrisk .7, general .5; max_escalations 2.

## Test (n=46), fixed system, run once
- NeuroRoute: 93.5% [84.8,100], 2030 ms cached / 2551 ms live, cost 464 / 520; gate 44/46.
- full pipeline 91.3% / 6808 ms / 2001; rag-large 91.3% / 3654; rag-medium 87.0% / 3552; always-large 80.4% / 3898; always-medium 76.1% / 2446; always-small 54.3% / 1491.
- vs always-medium: +17.4 pts [+6.5,+30.4]; latency -416 ms cached, +104 ms [-338,+565] live (no difference). vs full: +2.2 pts [0,6.5] (n.s.), -4778 ms cached / -4257 live.

## Dev (n=44)
NeuroRoute 97.7% / 1482 ms cached, 1970 ms live; full 97.7% / 6646 ms; always-medium 79.5% / 1940 ms.

## Ablations (ablation minus full, test latency): all accuracy equal except rules-only gate (91.3%)
no-escalation live -561 ms [-988,-215]; no-small +90; moderate-large +261; verify-risk +662; rules-only-gate +618 (gate 32/46, 4 top_of_ladder stops vs 1). Predictions declared in neuroroute/eval/ablations.py before running.

## Honest findings to keep in the write-up
- Escalation: 1 rescue (dev), 1 false alarm (test, squad-57280b2b, 4-7 s for a correct answer). Live cost +335 ms dev / +561 ms test. Thin evidence of value.
- Confidence signal: dev 0.99 vs 0.61 (n=2 wrong), test 0.98 vs 0.98 (0/3 wrong flagged). Only catches abstentions / ungrounded answers. Retrieval signal AUROC 0.21 (non-contributing).
- `grounded` is calibrated to medium's answer style (large's correct paraphrase scored 0.42 on dev squad-5728d940).
- Cost is a proxy. Dev in-sample (thresholds, exemplars, grounded fix, moderate prompt revised after first full run). No OCR/ASR implemented. Fixed baselines measured warm (best case for them).
- Expectation missed: declared gate accuracy 80-92% on test, got 95.7%.

## Remaining
Streamlit demo (app/streamlit_app.py), README (written), LICENSE name, requirements (matplotlib, streamlit), GitHub push, 2-3 min demo script.
