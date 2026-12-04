"""Sequential executor: runs a Plan node by node, tracing every call (latency, cost, tokens), then checks
confidence and escalates up the ladder while the answer is not trusted.

Stop reasons logged per query:
    confidence_passed  the answer reached the bucket's confidence bar (first try or after escalating)
    top_of_ladder      confidence is still low and there is no larger model to escalate to
    max_escalations    confidence is still low and the escalation allowance is spent
    budget_exhausted   the latency budget was spent: an optional node (e.g. verify) was skipped, or an
                       escalation was not started. The budget gates STARTING a step, not its duration
    max_steps          the plan plus escalations reached the step cap
    plan_complete      every node ran (only when confidence checking is disabled)
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from ..clients import CallResult, ModelClient
from ..components.retriever import Hit, Retriever
from ..components.tools import format_number, run_program
from ..components.verifier import verify_answer
from ..confidence.signals import DEFAULT_WEIGHTS, Confidence, assess
from ..eval.pipelines import CALC_SYSTEM
from ..eval.prompts import (CONTEXT_SHORT, SYSTEM_EXTRACT, format_context, max_tokens_for_bucket, system_for)
from ..estimator.gate import GateResult
from ..planner.plan import ConfidencePolicy, Node, Plan


@dataclass
class ExecResult:
    output: str
    stop_reason: str
    steps: list[dict[str, Any]] = field(default_factory=list)
    verdict: bool | None = None
    verifier_score: float | None = None
    answered_by: str | None = None      # slot that produced the final answer ("tool" for the calculator)
    confidence: float | None = None     # confidence of the answer that was returned (None = checking disabled)
    escalations: int = 0
    attempts: list[dict[str, Any]] = field(default_factory=list)   # one per answer: slot, score, signals, vetoes, answer


def _next_slot(ladder: list[str], slot: str) -> str | None:
    return ladder[ladder.index(slot) + 1] if slot in ladder and ladder.index(slot) + 1 < len(ladder) else None


class Executor:
    def __init__(self, client: ModelClient, retriever: Retriever, use_cache: bool = True,
                 confidence: ConfidencePolicy | None = None):
        self.client, self.retriever, self.use_cache = client, retriever, use_cache
        self.confidence = confidence or ConfidencePolicy()

    # ------------------------------------------------------------------------------------------
    def run(self, question: str, plan: Plan, gate: GateResult) -> ExecResult:
        tr = self.client.tracker
        st: dict[str, Any] = {"answer": None, "answered_by": None, "hits": list(gate.hits), "context": "",
                              "verdict": None, "score": None, "call": None}
        steps: list[dict[str, Any]] = []
        stop = "plan_complete"
        for i, node in enumerate(plan.nodes):
            if i >= plan.budget.max_steps:
                stop = "max_steps"
                break
            if node.optional and tr.current.latency_ms >= plan.budget.max_latency_ms:
                steps.append({"id": node.id, "kind": node.kind, "skipped": "budget_exhausted"})
                stop = "budget_exhausted"
                continue
            n_before = len(tr.current.nodes)
            getattr(self, f"_{node.kind}")(node, question, plan, gate, st)
            steps.append(self._step(node, tr.current.nodes[n_before:]))

        attempts: list[dict[str, Any]] = []
        escalations = 0
        final_conf: float | None = None
        if self.confidence.enabled and st["answer"] is not None:
            gen = [n for n in plan.nodes if n.kind == "generate"][-1]
            cur = gen.slot                                   # rung of the ladder the first answer came from
            conf = self._assess(plan, st, question, use_verifier=True)
            attempts.append(self._attempt(st["answered_by"], conf, st["answer"]))
            if stop == "plan_complete":                      # budget/step problems already ended the plan: no escalating
                stop = "confidence_passed"
                while conf.score < plan.min_confidence:
                    if escalations >= self.confidence.max_escalations:
                        stop = "max_escalations"
                        break
                    nxt = _next_slot(plan.ladder, cur)
                    if nxt is None:
                        stop = "top_of_ladder"
                        break
                    if tr.current.latency_ms >= plan.budget.max_latency_ms:
                        stop = "budget_exhausted"
                        break
                    if len(steps) >= plan.budget.max_steps:
                        stop = "max_steps"
                        break
                    node = Node(f"escalate{escalations + 1}", "generate", nxt,
                                {k: v for k, v in gen.params.items() if k != "only_if_unanswered"})
                    n_before = len(tr.current.nodes)
                    self._generate(node, question, plan, gate, st)
                    steps.append({**self._step(node, tr.current.nodes[n_before:]), "escalated_from": cur})
                    escalations += 1
                    cur = nxt
                    conf = self._assess(plan, st, question, use_verifier=False)    # the verifier saw the first answer only  
                    attempts.append(self._attempt(nxt, conf, st["answer"]))
            best = max(range(len(attempts)), key=lambda i: (attempts[i]["score"], i))   # ties: the larger model
            st["answer"], st["answered_by"] = attempts[best]["answer"], attempts[best]["slot"]
            final_conf = attempts[best]["score"]
        return ExecResult(output=st["answer"] or "", stop_reason=stop, steps=steps, verdict=st["verdict"],
                          verifier_score=st["score"], answered_by=st["answered_by"], confidence=final_conf,
                          escalations=escalations, attempts=attempts)

    # ---- confidence ----------------------------------------------------------------------------
    def _assess(self, plan: Plan, st: dict, question: str, use_verifier: bool) -> Confidence:
        call: CallResult | None = st["call"]
        meta = call.meta if call is not None else {}
        hits: list[Hit] = st["hits"]
        weights = {**DEFAULT_WEIGHTS.get(plan.bucket, {"well_formed": 1.0}), **self.confidence.weights.get(plan.bucket, {})}
        return assess(plan.bucket, st["answer"], context=st["context"] if plan.bucket == "moderate" else "", question=question,
                      top_sim=hits[0].score if hits else None, truncated=meta.get("done_reason") == "length",
                      think_unterminated=bool(meta.get("think_unterminated")),
                      verdict=st["verdict"] if use_verifier else None,
                      verifier_score=st["score"] if use_verifier else None, weights=weights)

    @staticmethod
    def _attempt(slot: str | None, conf: Confidence, answer: str) -> dict[str, Any]:
        return {"slot": slot, "score": conf.score, "signals": conf.signals, "vetoes": conf.vetoes, "answer": answer}

    @staticmethod
    def _step(node: Node, ran: list[CallResult]) -> dict[str, Any]:
        return {"id": node.id, "kind": node.kind, "slot": node.slot,
                "latency_ms": round(sum(n.latency_ms for n in ran), 1), "cost": round(sum(n.cost_proxy for n in ran), 1)}

    # ---- node handlers -------------------------------------------------------------------------
    def _fallback(self, node: Node, question: str, plan: Plan, gate: GateResult, st: dict) -> None:
        """Unsupported attachment: no OCR/ASR preprocessor is installed, so answer from the text part
        and log it. The call is traced so the demo and the report can count how often this happens."""
        self.client.tracker.record(CallResult(
            output="", slot="preprocess", model="none", latency_ms=0.0, tokens_in=0, tokens_out=0, cost_proxy=0.0,
            meta={"unsupported_modality": node.params.get("modality")}))

    def _retrieve(self, node: Node, question: str, plan: Plan, gate: GateResult, st: dict) -> None:
        k = int(node.params.get("k", 3))
        hits: list[Hit] = st["hits"]
        if len(hits) < k:                       # the gate skipped the embedding (a rule fired first)
            hits, rnode = self.retriever.search(question, k)
            self.client.tracker.record(rnode)
        st["hits"] = hits[:k]
        st["context"] = format_context(st["hits"])

    def _generate(self, node: Node, question: str, plan: Plan, gate: GateResult, st: dict) -> None:
        if node.params.get("only_if_unanswered") and st["answer"] is not None:
            return
        if node.params.get("template") == "context_short":
            system, prompt = SYSTEM_EXTRACT, CONTEXT_SHORT.format(context=st["context"], question=question)
        else:
            system, prompt = system_for(plan.bucket), question
        r = self.client.generate(node.slot, prompt, system=system, max_new_tokens=max_tokens_for_bucket(plan.bucket),
                                 use_cache=self.use_cache)
        st["answer"], st["answered_by"], st["call"] = r.output, node.slot, r

    def _calc(self, node: Node, question: str, plan: Plan, gate: GateResult, st: dict) -> None:
        r = self.client.generate(node.slot, question, system=CALC_SYSTEM, max_new_tokens=160, use_cache=self.use_cache)
        t0 = time.perf_counter()
        val, err = run_program(r.output)
        self.client.tracker.record(CallResult(
            output="" if val is None else format_number(val), slot="tool", model="calculator",
            latency_ms=(time.perf_counter() - t0) * 1000.0, tokens_in=0, tokens_out=0, cost_proxy=0.0,
            meta={"error": err}))
        if val is not None:
            st["answer"], st["answered_by"] = f"Answer: {format_number(val)}", "tool"

    def _verify(self, node: Node, question: str, plan: Plan, gate: GateResult, st: dict) -> None:
        if st["answer"] is None:
            return
        v, _ = verify_answer(self.client, question, st["answer"], st["context"], use_cache=self.use_cache)
        st["verdict"], st["score"] = v.agree, v.score