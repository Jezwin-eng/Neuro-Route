"""How well do the confidence signals separate right answers from wrong ones? DEV only, no model calls.

    python scripts/eval_confidence.py

The routed dev run has only a handful of wrong answers, too few to judge a confidence score. So this script scores
the answers every FIXED pipeline already produced on dev (always-small/medium/large, rag-*, full, calc-*; read from
data/results/*_dev.json) with the same signals the router uses, and reports:

  * AUROC: does a higher confidence rank right answers above wrong ones? (0.5 = chance, 1.0 = perfect)
  * at the policy threshold: how many wrong answers fall below the bar (would escalate) and how many right ones
    do (false alarms)

Caveats: the same 44 queries appear once per pipeline, so the rows are not independent; "truncated" is
approximated as tokens_out >= the reasoning token cap; only moderate (retrieval) and reasoning have signals that
can vary, since for the other buckets 'well_formed' is the only one and is almost always 1.
Test is never read here.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from neuroroute.clients import BackendError, load_config, make_client  # noqa: E402
from neuroroute.components.retriever import Hit, Retriever  # noqa: E402
from neuroroute.confidence.signals import assess  # noqa: E402
from neuroroute.eval.dataset import load_jsonl  # noqa: E402
from neuroroute.eval.prompts import REASONING_MAX_TOKENS, format_context  # noqa: E402
from neuroroute.eval.stats import auroc  # noqa: E402
from neuroroute.planner.plan import load_policy  # noqa: E402


def collect(results_dir: Path, split: str, passages: dict[str, str], questions: dict[str, str]) -> list[dict]:
    """One row per (fixed pipeline, query) that has a meaningful confidence: retrieval-based moderate answers
    and every reasoning answer."""
    rows: list[dict] = []
    for f in sorted(results_dir.glob(f"*_{split}.json")):
        if "neuroroute" in f.name:
            continue
        payload = json.loads(f.read_text())
        if payload.get("limit"):
            continue
        for r in payload["results"]:
            if r["bucket"] == "moderate":
                ids = (r.get("extra") or {}).get("hit_ids")
                if not ids:
                    continue                                        # closed-book moderate answer: nothing to ground in
                hits = [Hit(i, passages[i], 0.0) for i in ids if i in passages]
                conf = assess("moderate", r["output"], context=format_context(hits), question=questions.get(r["qid"], ""),
                              top_sim=(r.get("extra") or {}).get("top_score"))
            elif r["bucket"] == "reasoning":
                conf = assess("reasoning", r["output"], truncated=r.get("tokens_out", 0) >= REASONING_MAX_TOKENS)
            else:
                continue
            rows.append({"bucket": r["bucket"], "pipeline": r["pipeline"], "qid": r["qid"], "correct": bool(r["correct"]), "conf": conf})
    return rows


def analyse(rows: list[dict], thresholds: dict[str, float]) -> list[str]:
    lines: list[str] = []
    for bucket in ("moderate", "reasoning"):
        sub = [r for r in rows if r["bucket"] == bucket]
        if not sub:
            continue
        ok = [r["correct"] for r in sub]
        tau = thresholds[bucket]
        lines.append(f"\n{bucket}: {len(sub)} answers from {len({r['pipeline'] for r in sub})} pipelines "
                     f"({sum(ok)} right, {len(ok) - sum(ok)} wrong); policy bar {tau}")
        fmt = lambda v: "  n/a" if v is None else f"{v:5.3f}"  # noqa: E731
        lines.append(f"  AUROC fused confidence {fmt(auroc([r['conf'].score for r in sub], ok))}")
        for sig in sorted({k for r in sub for k in r["conf"].signals}):
            have = [r for r in sub if r["conf"].signals.get(sig) is not None]
            lines.append(f"  AUROC {sig:12s} {fmt(auroc([r['conf'].signals[sig] for r in have], [r['correct'] for r in have]))}"
                         f"   (n={len(have)}, mean {sum(r['conf'].signals[sig] for r in have) / len(have):.2f})")
        wrong, right = [r for r in sub if not r["correct"]], [r for r in sub if r["correct"]]
        lines.append(f"  below the bar (would escalate): {sum(r['conf'].score < tau for r in wrong)}/{len(wrong)} wrong answers, "
                     f"{sum(r['conf'].score < tau for r in right)}/{len(right)} right answers (false alarms)")
        lines.append(f"  {'pipeline':22s} {'n':>3s} {'wrong':>5s} {'flagged wrong':>14s} {'flagged right':>14s}")
        for p in sorted({r["pipeline"] for r in sub}):
            ps = [r for r in sub if r["pipeline"] == p]
            w, g = [r for r in ps if not r["correct"]], [r for r in ps if r["correct"]]
            lines.append(f"  {p:22s} {len(ps):>3d} {len(w):>5d} {sum(r['conf'].score < tau for r in w):>10d}/{len(w):<3d} "
                         f"{sum(r['conf'].score < tau for r in g):>10d}/{len(g):<3d}")
    return lines


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--policy", default=None)
    ap.add_argument("--results-dir", default=str(ROOT / "data/results"))
    args = ap.parse_args()
    cfg = load_config(args.config) if args.config else load_config()
    policy = load_policy(args.policy)
    try:
        retriever = Retriever.from_config(cfg, make_client(cfg).backend)
    except BackendError as e:
        print(f"ERROR: {e}")
        return 2
    passages = {p["id"]: p["text"] for p in retriever.passages}
    questions = {q.id: q.question for q in load_jsonl(ROOT / "data/eval/dev.jsonl")}
    rows = collect(Path(args.results_dir), "dev", passages, questions)
    print(f"=== confidence signals on DEV answers of the fixed pipelines ({len(rows)} scored answers) ===")
    print("\n".join(analyse(rows, policy.confidence.thresholds)))
    return 0


if __name__ == "__main__":
    sys.exit(main())