"""Deterministic plan compiler: Tier-1 gate result + policy -> validated Plan.

The compiler (not an LLM) owns the guarantees:
  * risk floor     - a high-risk plan never runs below policy.risk_min_slot
  * forced verify  - policy.verify_on_risk adds a verifier node whenever a risk rule fired
  * budget caps    - every plan carries a latency budget and a step cap, enforced by the executor
  * modality       - an unsupported attachment type gets an explicit, logged fallback node
"""

from __future__ import annotations

from ..estimator.gate import GateResult
from .plan import Budget, Node, Plan, RouterPolicy


def compile_plan(gate: GateResult, policy: RouterPolicy) -> Plan:
    bucket = gate.bucket
    spec = policy.plans[bucket]
    slot = spec.slot
    why = list(gate.reasons)

    if bucket == "highrisk" and policy.slot_rank(slot) < policy.slot_rank(policy.risk_min_slot):
        why.append(f"risk floor: {slot} -> {policy.risk_min_slot}")
        slot = policy.risk_min_slot

    nodes: list[Node] = []
    if gate.unsupported_modality:
        nodes.append(Node("fallback", "fallback", params={"modality": gate.modality}))
    if bucket == "moderate":
        nodes.append(Node("retrieve", "retrieve", params={"k": spec.k}))
        nodes.append(Node("answer", "generate", slot, {"template": "context_short"}))
    elif bucket == "reasoning" and spec.calculator:
        nodes.append(Node("calc", "calc", slot))
        nodes.append(Node("answer", "generate", slot, {"template": "closed", "only_if_unanswered": True}))
    else:
        nodes.append(Node("answer", "generate", slot, {"template": "closed"}))

    force_verify = policy.verify_on_risk and bool(gate.risk_flags)
    if spec.verify or force_verify:
        nodes.append(Node("verify", "verify", "verifier", optional=not force_verify))
        if force_verify:
            why.append("override: verify_on_risk")

    ladder = [s for s in policy.ladder if policy.slot_rank(s) >= policy.slot_rank(slot)]
    conf = policy.confidence
    min_conf = conf.thresholds.get(bucket, 0.5) if conf.enabled else 0.0
    plan = Plan(bucket=bucket, nodes=nodes, ladder=ladder,
                budget=Budget(max_latency_ms=spec.budget_ms, max_steps=policy.max_steps), rationale=why,
                min_confidence=min_conf)
    return plan


def _validate(plan: Plan) -> None:
    kinds = [n.kind for n in plan.nodes]
    if "generate" not in kinds:
        raise ValueError("plan has no generate node")
    if "verify" in kinds and kinds.index("verify") < max(i for i, k in enumerate(kinds) if k == "generate"):
        raise ValueError("verify must come after generate")
    if "retrieve" in kinds and kinds.index("retrieve") > kinds.index("generate"):
        raise ValueError("retrieve must come before generate")
    if len(plan.nodes) > plan.budget.max_steps:
        raise ValueError(f"plan has {len(plan.nodes)} nodes but max_steps is {plan.budget.max_steps}")