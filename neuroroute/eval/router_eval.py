"""Evaluation helpers for the Tier-1 gate and for the routed system (the logic behind
scripts/eval_gate.py and scripts/run_router.py, kept here so it can be unit-tested)."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Callable

from ..estimator.gate import Gate, GateResult
from ..router import NeuroRouter
from .dataset import BUCKETS, Query
from .pipelines import PipelineResult
from .scoring import score
from .stats import paired_diff_ci
from ..planner.plan import ROUTE_BUCKETS


# ---- gate alone ---------------------------------------------------------------------------------
def evaluate_gate(gate: Gate, queries: list[Query]) -> list[tuple[Query, GateResult]]:
    """Run only the gate. force_retrieval=True so every query has a similarity to calibrate against."""
    return [(q, gate.decide(q.question, force_retrieval=True)) for q in queries]


def confusion(rows: list[tuple[Query, GateResult]]) -> dict[str, Counter]:
    conf: dict[str, Counter] = {b: Counter() for b in BUCKETS}
    for q, g in rows:
        conf[q.bucket][g.bucket] += 1
    return conf


def format_confusion(conf: dict[str, Counter]) -> str:
    corner = "true \\ predicted"
    head = f"{corner:18s}" + "".join(f"{b:>11s}" for b in ROUTE_BUCKETS) + f"{'recall':>9s}"
    lines = [head]
    for t in BUCKETS:
        n = sum(conf[t].values())
        lines.append(f"{t:18s}" + "".join(f"{conf[t][p]:>11d}" for p in ROUTE_BUCKETS) + (f"{conf[t][t] / n:>9.0%}" if n else f"{'-':>9s}"))
    total = sum(sum(c.values()) for c in conf.values())
    right = sum(conf[b][b] for b in BUCKETS)
    lines.append(f"gate accuracy {right}/{total} = {right / total:.1%}" if total else "no queries")
    return "\n".join(lines)


def threshold_scan(rows: list[tuple[Query, GateResult]], attr: str = "top_sim", positive: str = "moderate",
                   exclude: tuple[str, ...] = ("highrisk", "reasoning")) -> dict:
    """Best threshold on one similarity for 'is this a <positive> query?', among queries no regex rule caught.
    Queries whose true bucket is in `exclude` are left out (an earlier check handles them). Reports the
    highest negative and lowest positive similarity: if max_neg < min_pos the classes are separable."""
    sub = [(q, getattr(g, attr)) for q, g in rows
           if g.rule_bucket is None and getattr(g, attr) is not None and q.bucket not in exclude]
    pos = [s for q, s in sub if q.bucket == positive]
    neg = [s for q, s in sub if q.bucket != positive]
    if not pos or not neg:
        return {}
    sims = sorted({s for _, s in sub})
    cands = [sims[0] - 1e-6] + [(a + b) / 2 for a, b in zip(sims, sims[1:])] + [sims[-1] + 1e-6]
    scored = [(sum((s >= t) == (q.bucket == positive) for q, s in sub) / len(sub), t) for t in cands]
    best = max(a for a, _ in scored)
    ts = [t for a, t in scored if a == best]
    return {"best_acc": best, "tau_lo": min(ts), "tau_hi": max(ts), "tau_mid": (min(ts) + max(ts)) / 2,
            "max_neg_sim": max(neg), "min_pos_sim": min(pos), "n": len(sub), "n_pos": len(pos)}


# ---- routed system -----------------------------------------------------------------------------
def run_router(router: NeuroRouter, queries: list[Query],
               on_result: Callable[[PipelineResult], None] | None = None) -> list[PipelineResult]:
    out: list[PipelineResult] = []
    for q in queries:
        rr = router.answer(q.question, qid=q.id)
        t = rr.trace
        llm = [n for n in t.nodes if n.slot not in ("retriever", "tool", "preprocess")]
        res = PipelineResult(
            qid=q.id, bucket=q.bucket, split=q.split, pipeline="neuroroute", correct=score(q, rr.output), output=rr.output,
            latency_ms=t.latency_ms, cost_proxy=t.cost_proxy, tokens_in=t.tokens_in, tokens_out=t.tokens_out,
            cold=any(n.cold for n in t.nodes), load_ms=sum(n.load_ms for n in t.nodes if n.cold),
            cached=all(n.cached for n in llm) if llm else False,
            extra={"pred_bucket": rr.gate.bucket, "plan": rr.plan.describe(), "stop_reason": rr.exec.stop_reason,
                   "answered_by": rr.exec.answered_by, "top_sim": None if rr.gate.top_sim is None else round(rr.gate.top_sim, 4),
                   "reasons": rr.plan.rationale, "verdict": rr.exec.verdict, "verifier_score": rr.exec.verifier_score,
                   "confidence": None if rr.exec.confidence is None else round(rr.exec.confidence, 3),
                   "min_confidence": rr.plan.min_confidence, "escalations": rr.exec.escalations,
                   "attempts": [{"slot": a["slot"], "score": round(a["score"], 3), "correct": score(q, a["answer"]),
                                 "vetoes": a["vetoes"]} for a in rr.exec.attempts]})
        out.append(res)
        if on_result:
            on_result(res)
    return out

def escalation_report(results: list[PipelineResult]) -> list[str]:
    """What confidence checking and escalation did: how well the score flags wrong first answers, what each
    escalation changed (rescued = first answer wrong, final right; harmed = the reverse) and what it cost.
    Needs results from run_router (attempts and min_confidence in `extra`)."""
    scored = [r for r in results if r.extra.get("attempts")]
    if not scored:
        return ["confidence checking is off: no attempts recorded"]
    first = [(r, r.extra["attempts"][0]) for r in scored]
    right, wrong = [a for _, a in first if a["correct"]], [a for _, a in first if not a["correct"]]
    flagged = lambda a, r: a["score"] < r.extra["min_confidence"]  # noqa: E731
    caught = sum(flagged(a, r) for r, a in first if not a["correct"])
    false_alarm = sum(flagged(a, r) for r, a in first if a["correct"])
    mean_c = lambda xs: f"{sum(a['score'] for a in xs) / len(xs):.2f}" if xs else "-"  # noqa: E731
    lines = [f"confidence of the first answer: mean {mean_c(right)} when right (n={len(right)}), "
             f"{mean_c(wrong)} when wrong (n={len(wrong)})",
             f"flagged below the bar: {caught}/{len(wrong)} wrong first answers, {false_alarm}/{len(right)} correct ones (false alarms)"]
    esc = [r for r in scored if r.extra["escalations"]]
    rescued = sum(1 for r in esc if not r.extra["attempts"][0]["correct"] and r.correct)
    harmed = sum(1 for r in esc if r.extra["attempts"][0]["correct"] and not r.correct)
    lines.append(f"escalated {len(esc)}/{len(scored)} queries: rescued {rescued}, harmed {harmed}, "
                 f"unchanged {len(esc) - rescued - harmed}")
    for r in esc:
        lines.append(f"  {r.qid:28s} " + " -> ".join(f"{a['slot']} {a['score']:.2f} {'ok' if a['correct'] else 'XX'}"
                                                     for a in r.extra["attempts"]) + f"   [{r.extra['stop_reason']}]")
    return lines


def paired_vs_fixed(results: list[PipelineResult], results_dir: Path, split: str,
                    systems: tuple[str, ...] = ("baseline_medium", "baseline_large", "pipeline_full", "pipeline_rag-medium")) -> list[str]:
    """Paired bootstrap differences (router minus fixed system) on the same queries."""
    mine = {r.qid: r for r in results}
    lines = [f"{'router minus':22s} {'acc diff [95% CI]':>28s} {'latency ms [95% CI]':>34s} {'cost [95% CI]':>28s}"]
    for name in systems:
        path = results_dir / f"{name}_{split}.json"
        if not path.exists():
            continue
        payload = json.loads(path.read_text())
        if payload.get("limit"):
            continue
        fixed = {r["qid"]: r for r in payload["results"]}
        ids = [q for q in mine if q in fixed]
        if len(ids) != len(mine):
            continue
        d_acc = paired_diff_ci([float(mine[q].correct) for q in ids], [float(fixed[q]["correct"]) for q in ids])
        d_lat = paired_diff_ci([mine[q].latency_ms for q in ids], [fixed[q]["latency_ms"] for q in ids])
        d_cost = paired_diff_ci([mine[q].cost_proxy for q in ids], [fixed[q]["cost_proxy"] for q in ids])
        label = payload["results"][0]["pipeline"]
        lines.append(f"{label:22s} {d_acc[0]:+.3f} [{d_acc[1]:+.3f},{d_acc[2]:+.3f}] {d_lat[0]:+9.0f} [{d_lat[1]:+7.0f},{d_lat[2]:+7.0f}] "
                     f"{d_cost[0]:+8.0f} [{d_cost[1]:+6.0f},{d_cost[2]:+6.0f}]")
    return lines