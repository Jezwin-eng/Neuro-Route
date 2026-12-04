"""Plan schema and routing policy. A Plan is the per-query computational pathway:
an ordered list of nodes, an escalation ladder and a budget. The policy is data (router.yaml), so the
choice of pipeline per bucket is changed by editing YAML after looking at dev results, not code."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

BUCKETS = ("easy", "moderate", "reasoning", "highrisk")          # ground-truth labels in the eval set
ROUTE_BUCKETS = (*BUCKETS, "general")                             # + the gate's safe default
NODE_KINDS = ("fallback", "retrieve", "generate", "calc", "verify")
REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class Node:
    id: str
    kind: str                         # one of NODE_KINDS
    slot: str | None = None           # model slot for generate / calc / verify
    params: dict[str, Any] = field(default_factory=dict)
    optional: bool = False            # optional nodes are skipped once the latency budget is spent


@dataclass
class Budget:
    max_latency_ms: float
    max_steps: int


@dataclass
class Plan:
    bucket: str
    nodes: list[Node]
    ladder: list[str]                 # slots to escalate through, cheapest first (used by the Phase-5 escalator)
    budget: Budget
    rationale: list[str] = field(default_factory=list)
    min_confidence: float = 0.0 

    def to_dict(self) -> dict:
        return asdict(self)

    def describe(self) -> str:
        return " -> ".join(n.kind + (f"({n.slot})" if n.slot else "") for n in self.nodes)


@dataclass
class PlanSpec:
    slot: str
    budget_ms: float
    k: int = 3
    calculator: bool = False          # reasoning: try the calculator tool first, chain-of-thought as fallback
    verify: bool = False              # append a verifier node
    

@dataclass
class ConfidencePolicy:
    """When to trust an answer and when to escalate (signals and fusion: neuroroute/confidence/signals.py)."""
    enabled: bool = True
    max_escalations: int = 2          # hops up the ladder per query; 0 = score the answer but never escalate
    thresholds: dict[str, float] = field(default_factory=lambda: {
        "easy": 0.5, "moderate": 0.6, "reasoning": 0.5, "highrisk": 0.7, "general": 0.5})
    weights: dict[str, dict[str, float]] = field(default_factory=dict)   # optional per-bucket override of the defaults

@dataclass
class RouterPolicy:
    retrieval_sim_threshold: float = 0.33
    risk_sim_threshold: float = 0.55
    easy_sim_threshold: float = 0.55
    math_threshold: int = 3
    top_k: int = 3
    risk_exemplars: str = "data/gate/risk_exemplars.txt"
    easy_exemplars: str = "data/gate/easy_exemplars.txt"
    ladder: tuple[str, ...] = ("small", "medium", "large")
    risk_min_slot: str = "medium"     # override rule: high-risk queries never run on a slot below this
    verify_on_risk: bool = False      # override rule: always verify when a risk rule fired
    max_steps: int = 6
    confidence: ConfidencePolicy = field(default_factory=ConfidencePolicy)
    plans: dict[str, PlanSpec] = field(default_factory=lambda: {
        "easy": PlanSpec("small", 3000),
        "moderate": PlanSpec("medium", 6000),
        "reasoning": PlanSpec("medium", 12000),
        "highrisk": PlanSpec("medium", 12000),
        "general": PlanSpec("medium", 8000),
    })

    

    def slot_rank(self, slot: str) -> int:
        return self.ladder.index(slot) if slot in self.ladder else len(self.ladder)

    def validate(self, slot_names: set[str] | None = None) -> None:
        c = self.confidence
        bad = [b for b in c.thresholds if b not in ROUTE_BUCKETS]
        if bad or any(not 0.0 <= t <= 1.0 for t in c.thresholds.values()) or c.max_escalations < 0:
            raise ValueError(f"bad confidence policy: unknown buckets {bad}, thresholds {c.thresholds}, "
                             f"max_escalations {c.max_escalations}")
        missing = [b for b in ROUTE_BUCKETS if b not in self.plans]
        if missing:
            raise ValueError(f"router policy has no plan for buckets: {missing}")
        for b, spec in self.plans.items():
            if spec.slot not in self.ladder:
                raise ValueError(f"plan {b!r}: slot {spec.slot!r} is not on the ladder {self.ladder}")
            if slot_names is not None and spec.slot not in slot_names:
                raise ValueError(f"plan {b!r}: slot {spec.slot!r} is not defined in models.yaml")


def load_policy(path: str | Path | None = None) -> RouterPolicy:
    p = Path(path) if path else REPO_ROOT / "router.yaml"
    raw = yaml.safe_load(p.read_text(encoding="utf-8")) if p.exists() else {}
    raw = raw or {}
    pol = RouterPolicy()
    gate = raw.get("gate", {})
    pol.retrieval_sim_threshold = float(gate.get("retrieval_sim_threshold", pol.retrieval_sim_threshold))
    pol.risk_sim_threshold = float(gate.get("risk_sim_threshold", pol.risk_sim_threshold))
    pol.easy_sim_threshold = float(gate.get("easy_sim_threshold", pol.easy_sim_threshold))
    pol.risk_exemplars = gate.get("risk_exemplars", pol.risk_exemplars)
    pol.easy_exemplars = gate.get("easy_exemplars", pol.easy_exemplars)
    pol.math_threshold = int(gate.get("math_threshold", pol.math_threshold))
    pol.top_k = int(gate.get("top_k", pol.top_k))
    pol.ladder = tuple(raw.get("ladder", pol.ladder))
    pol.risk_min_slot = raw.get("risk_min_slot", pol.risk_min_slot)
    pol.verify_on_risk = bool(raw.get("verify_on_risk", pol.verify_on_risk))
    pol.max_steps = int(raw.get("max_steps", pol.max_steps))
    conf = raw.get("confidence") or {}
    pol.confidence = ConfidencePolicy(
        enabled=bool(conf.get("enabled", True)),
        max_escalations=int(conf.get("max_escalations", pol.confidence.max_escalations)),
        thresholds={**pol.confidence.thresholds, **{b: float(t) for b, t in (conf.get("thresholds") or {}).items()}},
        weights={b: {k: float(v) for k, v in w.items()} for b, w in (conf.get("weights") or {}).items()})
    for bucket, d in (raw.get("plans") or {}).items():
        pol.plans[bucket] = PlanSpec(slot=d["slot"], budget_ms=float(d.get("budget_ms", 12000)), k=int(d.get("k", pol.top_k)),
                                     calculator=bool(d.get("calculator", False)), verify=bool(d.get("verify", False)))
    pol.validate()
    return pol