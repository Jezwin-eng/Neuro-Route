"""Logic behind the Streamlit demo. No Streamlit imports here, so it can be unit-tested with fake models.

One question is answered twice, one after the other (never concurrently, which would corrupt the latency numbers):
by NeuroRoute, and by a FIXED pipeline chosen in the sidebar. Every model call of both is traced, so the demo shows
per-node latency, tokens and cost, plus the router's gate decision, plan, confidence and escalations.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from neuroroute.eval.baselines import run_single_slot  # noqa: E402
from neuroroute.eval.dataset import Query, load_jsonl  # noqa: E402
from neuroroute.eval.pipelines import run_rag  # noqa: E402
from neuroroute.eval.scoring import score  # noqa: E402

# label -> (kind, slot). These are the same fixed systems the evaluation compares against.
FIXED: dict[str, tuple[str, str]] = {
    "always-medium (one model, closed-book)": ("single", "medium"),
    "always-large (one model, closed-book)": ("single", "large"),
    "RAG + medium": ("rag", "medium"),
    "full pipeline (RAG + large + verifier)": ("full", "large"),
}

# Dev-set queries worth showing first (the demo uses dev only; test stays untouched).
FEATURED: dict[str, str] = {
    "easy-02": "easy: goes to the small model",
    "easy-18": "easy, but the gate sends it to the safe default (still correct)",
    "risk-16": "high-risk: never runs below the medium model",
    "gsm8k-0615": "reasoning: chain of thought on the medium model",
    "squad-5726ee28708984140094d657": "retrieval: answer copied from a retrieved passage",
    "squad-56bf3e803aeaaa14008c9589": "retrieval: low confidence, escalates to the large model",
}


@dataclass
class Side:
    label: str
    answer: str
    latency_ms: float
    cost: float
    nodes: list[dict[str, Any]]
    correct: bool | None = None          # None = no reference answer (a free-text question)
    detail: dict[str, Any] = field(default_factory=dict)


def node_rows(trace) -> list[dict[str, Any]]:
    return [{"#": i, "slot": n.slot, "model": n.model, "latency ms": round(n.latency_ms), "tokens in": n.tokens_in,
             "tokens out": n.tokens_out, "cost": round(n.cost_proxy, 1), "replayed from cache": bool(n.cached),
             "model (re)load ms": round(n.load_ms) if n.cold else 0} for i, n in enumerate(trace.nodes, 1)]


class _Capture:
    """The fixed-pipeline helpers end the tracker themselves and return only a summary; this grabs the finished
    trace (with its nodes) on the way past, and puts the tracker back afterwards."""

    def __init__(self, tracker):
        self.tracker, self.trace, self._orig = tracker, None, tracker.end
        tracker.end = self._end

    def _end(self, log_name: str = "traces.jsonl"):
        self.trace = self._orig(log_name)
        return self.trace

    def restore(self) -> None:
        self.tracker.__dict__.pop("end", None)


def run_router_side(router, question: str, reference: Query | None = None, qid: str = "demo") -> tuple[Side, Any]:
    res = router.answer(question, qid=qid, log_name="demo_router.jsonl")
    attempts = [{"model slot": a["slot"], "confidence": round(a["score"], 2), "vetoes": ", ".join(a["vetoes"]) or "-"}
                for a in res.exec.attempts]
    detail = {"gate": res.gate.to_dict(), "bucket": res.gate.bucket, "gate_reasons": res.gate.reasons,
              "plan": res.plan.describe(), "plan_why": res.plan.rationale, "bar": res.plan.min_confidence,
              "confidence": res.exec.confidence, "escalations": res.exec.escalations, "stop_reason": res.exec.stop_reason,
              "answered_by": res.exec.answered_by, "attempts": attempts}
    side = Side("NeuroRoute", res.output, res.trace.latency_ms, res.trace.cost_proxy, node_rows(res.trace),
                score(reference, res.output) if reference is not None else None, detail)
    return side, res


def fixed_query_for(question: str, gate_bucket: str) -> Query:
    """A free-text question has no labelled bucket. The fixed pipelines use the prompt style of the gate's bucket
    (math-tutor prompt for math, extractive prompt for retrieval); that gives the baseline a small head start."""
    bucket = gate_bucket if gate_bucket in ("reasoning", "moderate") else "easy"
    return Query(id="adhoc", bucket=bucket, question=question, kind="nonempty")


def run_fixed_side(client, retriever, name: str, q: Query, k: int = 3) -> Side:
    kind, slot = FIXED[name]
    cap = _Capture(client.tracker)
    try:
        if kind == "single":
            r = run_single_slot(client, [q], slot)[0]
        else:
            r = run_rag(client, retriever, [q], slot, k, verify=(kind == "full"))[0]
    finally:
        cap.restore()
    trace = cap.trace
    extra = getattr(r, "extra", {}) or {}
    detail = {"verifier_agrees": extra.get("verdict"), "verifier_score": extra.get("verifier_score")} if kind == "full" else {}
    return Side(name, r.output, trace.latency_ms, trace.cost_proxy, node_rows(trace),
                None if q.kind == "nonempty" else bool(r.correct), detail)


def ratio(a: float, b: float) -> float | None:
    return a / b if b > 0 else None


def load_dev_examples(path: Path | None = None) -> list[Query]:
    """Dev queries, the featured ones first."""
    qs = load_jsonl(path or ROOT / "data/eval/dev.jsonl")
    first = [q for qid in FEATURED for q in qs if q.id == qid]
    return first + [q for q in qs if q.id not in FEATURED]