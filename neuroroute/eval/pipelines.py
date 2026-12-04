"""Fixed multi-component pipelines used as stronger baselines than closed-book always-<slot>.

rag-small / rag-large : retrieve -> one model
full                  : retrieve -> large -> verifier (the verdict is logged; the answer is unchanged)
calc-small            : small model writes a calculator program -> tool (reasoning bucket only)

Every node is traced, so latency/cost are the sums over retriever + LLM(s) + tool.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable

from ..clients import CallResult, ModelClient
from ..components.retriever import Retriever
from ..components.tools import format_number, run_program
from ..components.verifier import verify_answer
from .baselines import QueryResult
from .dataset import Query
from .prompts import CONTEXT_SHORT, SYSTEM_EXTRACT, build_prompt, format_context, max_tokens_for
from .scoring import score

CONTEXT_PROMPT = ("Context:\n{context}\n\nQuestion: {question}\n\n"
                  "Use the context if it is relevant; otherwise answer from your own knowledge.")
CALC_SYSTEM = (
    "Translate the math word problem into a short calculation program. Use one assignment per line "
    "(name = expression), using only numbers, previously defined names, + - * / ** ( ) and round(). "
    "The last line must be: answer = <expression>. Output only the program, with no explanation."
)


@dataclass
class PipelineResult(QueryResult):
    extra: dict = field(default_factory=dict)


def _finish(client: ModelClient, q: Query, pipeline: str, output: str, extra: dict) -> PipelineResult:
    t = client.tracker.end(log_name=f"pipeline_{pipeline}.jsonl")
    llm = [n for n in t.nodes if n.slot not in ("retriever", "tool")]
    return PipelineResult(
        qid=q.id, bucket=q.bucket, split=q.split, pipeline=pipeline, correct=score(q, output), output=output,
        latency_ms=t.latency_ms, cost_proxy=t.cost_proxy, tokens_in=t.tokens_in, tokens_out=t.tokens_out,
        cold=any(n.cold for n in t.nodes), load_ms=sum(n.load_ms for n in t.nodes if n.cold),
        cached=all(n.cached for n in llm) if llm else False, extra=extra,
    )


def run_rag(client: ModelClient, retriever: Retriever, queries: list[Query], slot: str, k: int = 3,
            verify: bool = False, on_result: Callable[[PipelineResult], None] | None = None) -> list[PipelineResult]:
    name = "full" if verify else f"rag-{slot}"
    out: list[PipelineResult] = []
    for q in queries:
        client.tracker.begin(q.id)
        hits, node = retriever.search(q.question, k)
        client.tracker.record(node)
        context = format_context(hits)
        if q.bucket == "moderate":
            system, tmpl = SYSTEM_EXTRACT, CONTEXT_SHORT
        else:
            system, tmpl = build_prompt(q)[0], CONTEXT_PROMPT
        r = client.generate(slot, tmpl.format(context=context, question=q.question),
                            system=system, max_new_tokens=max_tokens_for(q), use_cache=True)
        ids = [h.id for h in hits]
        extra: dict = {"top_score": round(hits[0].score, 4) if hits else None, "hit_ids": ids}
        if q.meta.get("passage_id"):
            extra["gold_in_topk"] = q.meta["passage_id"] in ids
        if verify:
            v, _ = verify_answer(client, q.question, r.output, context)
            extra.update(verdict=v.agree, verifier_score=v.score)
        res = _finish(client, q, name, r.output, extra)
        out.append(res)
        if on_result:
            on_result(res)
    return out


def run_calc(client: ModelClient, queries: list[Query], slot: str = "small",
             on_result: Callable[[PipelineResult], None] | None = None) -> list[PipelineResult]:
    out: list[PipelineResult] = []
    for q in queries:
        client.tracker.begin(q.id)
        r = client.generate(slot, q.question, system=CALC_SYSTEM, max_new_tokens=160, use_cache=True)
        t0 = time.perf_counter()
        val, err = run_program(r.output)
        client.tracker.record(CallResult(
            output="" if val is None else format_number(val), slot="tool", model="calculator",
            latency_ms=(time.perf_counter() - t0) * 1000.0, tokens_in=0, tokens_out=0, cost_proxy=0.0))
        output = "" if val is None else f"Answer: {format_number(val)}"
        res = _finish(client, q, f"calc-{slot}", output, {"tool_error": err, "program": r.output[:300]})
        out.append(res)
        if on_result:
            on_result(res)
    return out