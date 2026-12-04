"""Fixed pipelines (the thing NeuroRoute must beat) and result summaries."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from statistics import mean
from typing import Callable


from ..clients import ModelClient
from .dataset import BUCKETS, Query
from .prompts import build_prompt,max_tokens_for
from .scoring import score


@dataclass
class QueryResult:
    qid: str
    bucket: str
    split: str | None
    pipeline: str
    correct: bool
    output: str
    latency_ms: float      # original measured wall-clock (also for cached results)
    cost_proxy: float
    tokens_in: int
    tokens_out: int
    cold: bool             # this call included a model (re)load
    load_ms: float
    cached: bool

    def to_dict(self) -> dict:
        return asdict(self)



def run_single_slot(
    client: ModelClient,
    queries: list[Query],
    slot: str,
    max_new_tokens: int | None = None,
    on_result: Callable[[QueryResult], None] | None = None,
) -> list[QueryResult]:
    """Always-<slot> baseline: every query, one model, closed-book, results cached."""
    out: list[QueryResult] = []
    for q in queries:
        system, prompt = build_prompt(q)
        client.tracker.begin(q.id)
        r = client.generate(slot, prompt, system=system, max_new_tokens=max_new_tokens or max_tokens_for(q), use_cache=True)
        client.tracker.end(log_name=f"baseline_{slot}.jsonl")
        res = QueryResult(
            qid=q.id, bucket=q.bucket, split=q.split, pipeline=f"always-{slot}",
            correct=score(q, r.output), output=r.output, latency_ms=r.latency_ms,
            cost_proxy=r.cost_proxy, tokens_in=r.tokens_in, tokens_out=r.tokens_out,
            cold=r.cold, load_ms=r.load_ms, cached=r.cached,
        )
        out.append(res)
        if on_result:
            on_result(res)
    return out


def _agg(rs: list[QueryResult]) -> dict:
    warm = [r.latency_ms for r in rs if not r.cold]
    return {
        "n": len(rs),
        "accuracy": round(mean(r.correct for r in rs), 4) if rs else None,
        "mean_latency_ms": round(mean(r.latency_ms for r in rs), 1) if rs else None,
        "warm_mean_latency_ms": round(mean(warm), 1) if warm else None,  # excludes calls that reloaded a model
        "mean_cost_proxy": round(mean(r.cost_proxy for r in rs), 1) if rs else None,
        "n_cold": sum(r.cold for r in rs),
    }


def summarize(results: list[QueryResult]) -> dict:
    s = {"overall": _agg(results)}
    for b in BUCKETS:
        sub = [r for r in results if r.bucket == b]
        if sub:
            s[b] = _agg(sub)
    return s


def format_table(summaries: dict[str, dict]) -> str:
    """summaries: pipeline name -> summarize() output. One row per pipeline and bucket."""
    head = f"{'pipeline':16s} {'bucket':10s} {'n':>3s} {'acc':>6s} {'lat ms':>8s} {'warm ms':>8s} {'cost':>9s}"
    lines = [head, "-" * len(head)]
    for name, s in summaries.items():
        for bucket in ("overall", *BUCKETS):
            if bucket not in s:
                continue
            a = s[bucket]
            lines.append(f"{name:16s} {bucket:10s} {a['n']:>3d} {a['accuracy']:>6.1%} "
                         f"{a['mean_latency_ms']:>8.0f} {(a['warm_mean_latency_ms'] or 0):>8.0f} {a['mean_cost_proxy']:>9.0f}")
    return "\n".join(lines)
