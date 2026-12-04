"""Pre-declared ablations: each one removes or swaps ONE design decision of the routed system.

    python scripts/run_router.py --ablation no-small            # dev, to see what the decision is worth
    python scripts/run_router.py --split test --final --ablation no-small

The list and the predictions below are written BEFORE any ablation is run (commit this file first). On dev they
show what each decision is worth; on test they are reported descriptively next to the frozen system and never used
to pick a configuration. Each ablation changes the policy in memory only: router.yaml stays untouched.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from ..planner.plan import RouterPolicy


@dataclass(frozen=True)
class Ablation:
    description: str
    prediction: str
    apply: Callable[[RouterPolicy], None]


def _no_escalation(p: RouterPolicy) -> None:
    p.confidence.max_escalations = 0


def _no_small(p: RouterPolicy) -> None:
    p.plans["easy"].slot = "medium"


def _moderate_large(p: RouterPolicy) -> None:
    p.plans["moderate"].slot = "large"


def _verify_risk(p: RouterPolicy) -> None:
    p.plans["highrisk"].verify = True


def _rules_only_gate(p: RouterPolicy) -> None:
    p.risk_exemplars = ""
    p.easy_exemplars = ""


ABLATIONS: dict[str, Ablation] = {
    "no-escalation": Ablation(
        "confidence is still computed, but a low-confidence answer is never re-run on a larger model",
        "accuracy at most as high as the full system, lower by the number of queries escalation rescued "
        "(one on dev); latency slightly lower",
        _no_escalation),
    "no-small": Ablation(
        "the easy bucket runs on the medium model instead of the small one (the small tier is never used)",
        "accuracy within one query of the full system; mean latency and cost higher, because easy queries "
        "now pay for the GPU model",
        _no_small),
    "moderate-large": Ablation(
        "retrieval queries start on the large model instead of the medium one (large becomes a first choice, "
        "not an escalation target)",
        "accuracy within a couple of queries of the full system (rag-large vs rag-medium on dev: +2.3 points); "
        "latency and cost clearly higher. In a live run the medium<->large swaps add to that",
        _moderate_large),
    "verify-risk": Ablation(
        "high-risk plans append a verifier node (a second model checks the first answer)",
        "accuracy within one query of the full system (dev high-risk is already 100%); latency up by roughly the "
        "verifier's cost per high-risk query; a verifier 'disagree' can now trigger an escalation",
        _verify_risk),
    "rules-only-gate": Ablation(
        "the gate loses both exemplar-similarity checks and keeps only the regex rules and the retrieval score",
        "gate accuracy clearly lower. End-to-end accuracy about unchanged, because 'general' and 'highrisk' run the "
        "same plan (so the risk detector has no measured end-to-end effect); latency higher, since easy queries "
        "stop reaching the small model",
        _rules_only_gate),
}


def apply_ablation(policy: RouterPolicy, name: str) -> Ablation:
    if name not in ABLATIONS:
        raise KeyError(f"unknown ablation {name!r}; choose from {sorted(ABLATIONS)}")
    ab = ABLATIONS[name]
    ab.apply(policy)
    return ab