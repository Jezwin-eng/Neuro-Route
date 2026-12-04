"""NeuroRouter: the whole path in one call.

    question -> Tier-1 gate -> plan compiler -> executor -> answer (+ full trace)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .clients import ModelClient, QueryTrace
from .components.retriever import Retriever
from .estimator.gate import Gate, GateResult, PrototypeSet
from .executor.executor import ExecResult, Executor
from .planner.compiler import compile_plan
from .planner.plan import REPO_ROOT, Plan, RouterPolicy


@dataclass
class RouterResult:
    output: str
    gate: GateResult
    plan: Plan
    exec: ExecResult
    trace: QueryTrace

    def summary(self) -> dict[str, Any]:
        return {"bucket": self.gate.bucket, "plan": self.plan.describe(), "stop_reason": self.exec.stop_reason,
                "latency_ms": round(self.trace.latency_ms, 1), "cost_proxy": round(self.trace.cost_proxy, 1),
                "answered_by": self.exec.answered_by, "confidence": self.exec.confidence,
                "escalations": self.exec.escalations, "reasons": self.plan.rationale}


def make_gate(retriever: Retriever, tracker, policy: RouterPolicy) -> Gate:
    """Gate wired from the policy: thresholds plus the two exemplar indexes (missing file -> that check is off)."""
    def protos(rel: str):
        if not rel:                                  # empty path = this check is switched off on purpose (ablation)
            return None
        path = REPO_ROOT / rel
        if not path.exists():
            print(f"WARNING: exemplar file {rel} not found; that similarity check is disabled")
            return None
        return PrototypeSet.from_file(retriever.embedder, path)

    return Gate(retriever, tracker, policy.retrieval_sim_threshold, policy.math_threshold, policy.top_k,
                risk_protos=protos(policy.risk_exemplars), risk_threshold=policy.risk_sim_threshold,
                easy_protos=protos(policy.easy_exemplars), easy_threshold=policy.easy_sim_threshold)


class NeuroRouter:
    def __init__(self, client: ModelClient, retriever: Retriever, policy: RouterPolicy, use_cache: bool = True):
        self.client, self.policy = client, policy
        self.gate = make_gate(retriever, client.tracker, policy)
        self.executor = Executor(client, retriever, use_cache=use_cache, confidence=policy.confidence)

    def answer(self, question: str, qid: str = "adhoc", attachments: list[dict] | None = None,
               log_name: str = "router.jsonl") -> RouterResult:
        self.client.tracker.begin(qid)
        gate = self.gate.decide(question, attachments)
        plan = compile_plan(gate, self.policy)
        result = self.executor.run(question, plan, gate)
        trace = self.client.tracker.end(log_name=log_name)
        return RouterResult(output=result.output, gate=gate, plan=plan, exec=result, trace=trace)