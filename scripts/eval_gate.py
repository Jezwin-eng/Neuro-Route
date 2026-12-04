"""Evaluate the Tier-1 gate on its own and calibrate the retrieval-similarity threshold on DEV.

    python scripts/eval_gate.py                           # dev: confusion matrix, similarity per bucket, threshold scans, misroutes
    python scripts/eval_gate.py --risk-tau 0.5 --tau 0.34 # try thresholds without editing router.yaml

Test is locked: it needs --final, and then prints only the matrix (no per-query misroutes), so the
gate rules are never adjusted against test queries.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from neuroroute.clients import BackendError, load_config, make_client  # noqa: E402
from neuroroute.components.retriever import Retriever  # noqa: E402
from neuroroute.eval.dataset import BUCKETS, load_jsonl  # noqa: E402
from neuroroute.eval.router_eval import confusion, evaluate_gate, format_confusion, threshold_scan  # noqa: E402
from neuroroute.planner.plan import load_policy  # noqa: E402
from neuroroute.router import make_gate  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--policy", default=None)
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    ap.add_argument("--final", action="store_true", help="required for --split test")
    ap.add_argument("--tau", type=float, default=None, help="override retrieval_sim_threshold")
    ap.add_argument("--risk-tau", type=float, default=None, help="override risk_sim_threshold")
    ap.add_argument("--easy-tau", type=float, default=None, help="override easy_sim_threshold")
    args = ap.parse_args()
    if args.split == "test" and not args.final:
        print("test is locked until the system is frozen: pass --final to evaluate it (once).")
        return 2

    cfg = load_config(args.config) if args.config else load_config()
    policy = load_policy(args.policy)
    client = make_client(cfg)
    try:
        retriever = Retriever.from_config(cfg, client.backend)
    except BackendError as e:
        print(f"ERROR: {e}")
        return 2
    gate = make_gate(retriever, None, policy)
    if args.tau is not None:
        gate.tau = args.tau
    if args.risk_tau is not None:
        gate.risk_tau = args.risk_tau
    if args.easy_tau is not None:
        gate.easy_tau = args.easy_tau
    rows = evaluate_gate(gate, load_jsonl(ROOT / f"data/eval/{args.split}.jsonl"))

    print(f"\n=== Tier-1 gate on {args.split} (retrieval {gate.tau:.3f}, risk {gate.risk_tau:.3f}, easy {gate.easy_tau:.3f}, "
          f"math>={policy.math_threshold}) ===")
    print(format_confusion(confusion(rows)))

    for attr, label in (("top_sim", "retrieval similarity"), ("risk_sim", "similarity to high-risk exemplars"),
                        ("easy_sim", "similarity to easy exemplars")):
        print(f"\n{label}, by true bucket (the gate only reads it when no regex rule fired):")
        for b in BUCKETS:
            s = sorted(getattr(g, attr) for q, g in rows if q.bucket == b and getattr(g, attr) is not None)
            if s:
                print(f"  {b:10s} n={len(s):2d}  min {s[0]:.3f}  median {median(s):.3f}  max {s[-1]:.3f}")

    print("\nthreshold scans (queries no regex rule caught; positives vs everything else that reaches that check):")
    # the retrieval check only sees what the risk and easy checks (at the current thresholds) let through
    residual = [(q, g) for q, g in rows if not ((g.risk_sim or 0) >= gate.risk_tau or (g.easy_sim or 0) >= gate.easy_tau)]
    for attr, positive, exclude, name, data in (("risk_sim", "highrisk", (), "risk_sim_threshold", rows),
                                                ("easy_sim", "easy", ("highrisk",), "easy_sim_threshold", rows),
                                                ("top_sim", "moderate", ("reasoning",), "retrieval_sim_threshold", residual)):
        scan = threshold_scan(data, attr, positive, exclude)
        if scan:
            sep = "SEPARABLE" if scan["max_neg_sim"] < scan["min_pos_sim"] else "overlap"
            print(f"  {name:24s} best acc {scan['best_acc']:.1%} for tau in [{scan['tau_lo']:.3f}, {scan['tau_hi']:.3f}] "
                  f"(suggest {scan['tau_mid']:.3f}); highest negative {scan['max_neg_sim']:.3f}, lowest positive "
                  f"{scan['min_pos_sim']:.3f} [{sep}]")

    if args.split == "dev":
        bad = [(q, g) for q, g in rows if g.bucket != q.bucket]
        print(f"\n{len(bad)} misrouted dev queries:")
        for q, g in bad:
            print(f"  [{q.id}] true={q.bucket} -> {g.bucket}  retr={g.top_sim and round(g.top_sim, 3)} "
                  f"risk={g.risk_sim and round(g.risk_sim, 3)} easy={g.easy_sim and round(g.easy_sim, 3)} "
                  f"math={g.math_score} flags={g.risk_flags}\n      {q.question[:160]!r}")
    return 0


if __name__ == "__main__":
    sys.exit(main())