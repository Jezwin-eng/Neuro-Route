"""Run the full routed system (gate -> compiler -> executor) on an eval split and compare it with the fixed systems.

    python scripts/run_router.py --limit 8          # smoke test on dev
    python scripts/run_router.py                    # dev
    python scripts/run_router.py --final            # test: ONCE, after the policy and thresholds are frozen on dev

LLM calls use the response cache, so calls identical to ones already made by the baselines/pipelines are free
and report their original measured latency. Model-swap effects therefore come from the later LIVE run
(--no-cache), which also shuffles query order the way real traffic would arrive.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from neuroroute.clients import BackendError, load_config, make_client  # noqa: E402
from neuroroute.components.retriever import Retriever  # noqa: E402
from neuroroute.eval.ablations import ABLATIONS, apply_ablation  # noqa: E402
from neuroroute.eval.baselines import format_table, summarize  # noqa: E402
from neuroroute.eval.dataset import BUCKETS, load_jsonl  # noqa: E402
from neuroroute.eval.router_eval import escalation_report, paired_vs_fixed, run_router  # noqa: E402
from neuroroute.planner.plan import load_policy  # noqa: E402
from neuroroute.router import NeuroRouter  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--policy", default=None)
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    ap.add_argument("--final", action="store_true", help="required for --split test")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--no-cache", action="store_true", help="live run: no response cache, shuffled order")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--no-escalation", action="store_true", help="same as --ablation no-escalation")
    ap.add_argument("--ablation", choices=sorted(ABLATIONS), default=None,
                    help="run one pre-declared ablation (neuroroute/eval/ablations.py); policy changed in memory only")
    ap.add_argument("--out-dir", default=str(ROOT / "data/results"))
    args = ap.parse_args()
    if args.split == "test" and not args.final:
        print("test is locked until the system is frozen: pass --final to run it (once).")
        return 2

    cfg = load_config(args.config) if args.config else load_config()
    policy = load_policy(args.policy)
    if args.no_escalation:
        if args.ablation not in (None, "no-escalation"):
            print("--no-escalation and --ablation are different ablations; run them one at a time.")
            return 2
        args.ablation = "no-escalation"
    if args.ablation:
        ab = apply_ablation(policy, args.ablation)
        print(f"ABLATION {args.ablation}: {ab.description}\n  declared prediction: {ab.prediction}\n")
    policy.validate(set(cfg.slots))
    client = make_client(cfg, use_disk_cache=not args.no_cache)
    try:
        retriever = Retriever.from_config(cfg, client.backend)
    except BackendError as e:
        print(f"ERROR: {e}")
        return 2
    router = NeuroRouter(client, retriever, policy, use_cache=not args.no_cache)

    queries = load_jsonl(ROOT / f"data/eval/{args.split}.jsonl")
    if args.limit:
        groups = [[q for q in queries if q.bucket == b] for b in BUCKETS]
        queries = [g[i] for i in range(max(map(len, groups))) for g in groups if i < len(g)][: args.limit]
    if args.no_cache:
        random.Random(args.seed).shuffle(queries)

    print(f"policy: tau={policy.retrieval_sim_threshold}  math>={policy.math_threshold}  "
          + "  ".join(f"{b}->{policy.plans[b].slot}" for b in BUCKETS))
    show = lambda r: print(f"  {r.qid:26s} {'ok ' if r.correct else 'XX '} {r.latency_ms:7.0f} ms  "  # noqa: E731
                           f"{r.bucket[:6]:6s}->{r.extra['pred_bucket'][:6]:6s} conf {r.extra['confidence'] if r.extra['confidence'] is not None else '-':>5}"
                           f"{' ESC' if r.extra['escalations'] else '    '} {r.extra['plan']}")
    results = run_router(router, queries, on_result=show)

    print(f"\n=== neuroroute on {args.split} ===")
    print(format_table({"neuroroute": summarize(results)}))
    gate_ok = sum(r.bucket == r.extra["pred_bucket"] for r in results)
    print(f"\ngate accuracy {gate_ok}/{len(results)}   stop reasons {dict(Counter(r.extra['stop_reason'] for r in results))}"
          f"   plans {dict(Counter(r.extra['plan'] for r in results))}")

    print("\n" + "\n".join(escalation_report(results)))    
    wrong_route = [r for r in results if r.bucket != r.extra["pred_bucket"]]
    if args.split == "dev" and wrong_route:
        print("misrouted:", ", ".join(f"{r.qid}({r.bucket[:4]}->{r.extra['pred_bucket'][:4]}, {'ok' if r.correct else 'XX'})" for r in wrong_route))
    if not args.limit and not args.no_cache:
        print("\n" + "\n".join(paired_vs_fixed(results, Path(args.out_dir), args.split)))

    suffix = "_limit" + str(args.limit) if args.limit else ("_live" if args.no_cache else "")
    if args.ablation:
        suffix += "_noesc" if args.ablation == "no-escalation" else f"_abl-{args.ablation}"
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"pipeline_neuroroute_{args.split}{suffix}.json").write_text(json.dumps({
        "split": args.split, "pipeline": "neuroroute", "limit": args.limit, "live": args.no_cache, "ablation": args.ablation,
        "policy": {"tau": policy.retrieval_sim_threshold, "math": policy.math_threshold,
                   "plans": {b: vars(s) for b, s in policy.plans.items()},
                   "confidence": {"enabled": policy.confidence.enabled, "max_escalations": policy.confidence.max_escalations,
                                  "thresholds": policy.confidence.thresholds}},
        "summary": summarize(results), "results": [r.to_dict() for r in results]}, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())