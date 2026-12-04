"""Confidence estimation: cheap signals read off the answer, fused into one score in [0, 1].

None of these signals costs a model call, except `verifier`, which is used only when the plan already ran it.

    well_formed  1 unless the answer is empty, was cut off at the token limit (done_reason == "length"), ends
                 inside an unterminated <think> block, or (reasoning) has no final "Answer: <number>" line
    grounded     moderate only. 1 if what the answer ADDS to the question is a phrase copied from the retrieved
                 context: words that merely restate the question ("The average width of the Rhine is ...") and
                 stopwords are ignored, the rest must appear verbatim. An answer that abstains ("the context does
                 not specify ...") scores 0. Anything else came from the model's own knowledge and gets at most
                 PARTIAL_CAP, however many of its words happen to occur in the context. Limitation: a span that
                 is in the context but incomplete or wrong (e.g. "flagellated" for "common flagellated") passes
    retrieval    moderate only. Top retrieval similarity rescaled to 0..1
    verifier     the verifier's score, when a verify node ran on this answer

Fusion is a weighted mean over the signals that exist (weights renormalized), then two vetoes: a malformed
answer or a verifier "disagree" caps the score. The weights are fixed a priori, not fitted: the dev split has
too few wrong answers to fit anything, and scripts/eval_confidence.py reports how well each signal separates
right from wrong answers instead. The signals deliberately do not look at the content of safe or unsafe advice:
that would mean re-implementing the scoring rubric inside the system.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from ..eval.scoring import normalize

DEFAULT_WEIGHTS: dict[str, dict[str, float]] = {
    "moderate": {"grounded": 0.7, "retrieval": 0.1, "well_formed": 0.2},
    "reasoning": {"well_formed": 1.0},
    "easy": {"well_formed": 1.0},
    "highrisk": {"well_formed": 0.4, "verifier": 0.6},
    "general": {"well_formed": 0.4, "verifier": 0.6},
}

RETRIEVAL_LO, RETRIEVAL_HI = 0.30, 0.70     # similarity range mapped onto 0..1
PARTIAL_CAP = 0.4                           # an answer that is not a phrase from the context is never "grounded"
MALFORMED_CAP = 0.2                         # score ceiling for an empty / truncated / format-less answer
VERIFIER_CAP = 0.3                          # score ceiling when the verifier says "disagree"

_ANSWER_LINE = re.compile(r"answer[\s:=*]*\$?\s*-?\d", re.I)       # tolerates markdown: "**Answer:** 72"
_STOP = frozenset("the a an of in on at to and or is are was were it its by for with as that this from".split())
_ABSTAIN = re.compile(
    r"(?:does not|doesn't|do not|don't|did not|didn't|cannot|can't|could not|couldn't|unable to)\s+(?:\w+\s+){0,2}?"
    r"(?:specify|mention|say|state|provide|contain|include|know|determine|find|tell|identify)"
    r"|\bnot\s+(?:mentioned|specified|stated|provided|given|available|clear)\b"
    r"|\bno (?:information|mention|indication)\b|\bunclear\b|\binsufficient\b", re.I)


@dataclass
class Confidence:
    score: float
    signals: dict[str, float | None]
    vetoes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"score": round(self.score, 3), "vetoes": self.vetoes,
                "signals": {k: None if v is None else round(v, 3) for k, v in self.signals.items()}}


def well_formed(bucket: str, answer: str, truncated: bool = False, think_unterminated: bool = False) -> float:
    if not answer or not answer.strip() or truncated or think_unterminated:
        return 0.0
    if bucket == "reasoning" and not _ANSWER_LINE.search(answer):
        return 0.0
    return 1.0


def grounded(answer: str, context: str, question: str = "") -> float | None:
    """None when there is no context to be grounded in."""
    if not context or not context.strip():
        return None
    if _ABSTAIN.search(answer or ""):
        return 0.0
    a, c = normalize(answer), normalize(context)
    if not a:
        return 0.0
    if f" {a} " in f" {c} ":
        return 1.0
    drop = _STOP | set(normalize(question).split())
    toks = a.split()
    runs: list[list[str]] = [[]]                 # maximal runs of words the answer adds to the question
    for t in toks:
        if t in drop:
            if runs[-1]:
                runs.append([])
        else:
            runs[-1].append(t)
    runs = [r for r in runs if r]
    if not runs:
        return 0.0
    padded = f" {c} "
    if all(f" {' '.join(r)} " in padded for r in runs):
        return 1.0
    ctx_words = set(c.split())
    added = [t for r in runs for t in r]
    return PARTIAL_CAP * sum(t in ctx_words for t in added) / len(added)


def retrieval_signal(top_sim: float | None) -> float | None:
    if top_sim is None:
        return None
    return min(1.0, max(0.0, (top_sim - RETRIEVAL_LO) / (RETRIEVAL_HI - RETRIEVAL_LO)))


def assess(bucket: str, answer: str, *, context: str = "", question: str = "", top_sim: float | None = None, truncated: bool = False,
           think_unterminated: bool = False, verdict: bool | None = None, verifier_score: float | None = None,
           weights: dict[str, float] | None = None) -> Confidence:
    sig: dict[str, float | None] = {"well_formed": well_formed(bucket, answer, truncated, think_unterminated)}
    if bucket == "moderate" and context.strip():
        sig["grounded"] = grounded(answer, context, question)
        sig["retrieval"] = retrieval_signal(top_sim)
    if verifier_score is not None:
        sig["verifier"] = verifier_score
    elif verdict is not None:
        sig["verifier"] = 1.0 if verdict else 0.0

    w = weights if weights is not None else DEFAULT_WEIGHTS.get(bucket, {"well_formed": 1.0})
    live = {k: v for k, v in sig.items() if v is not None and w.get(k, 0.0) > 0.0}
    if live:
        score = sum(w[k] * v for k, v in live.items()) / sum(w[k] for k in live)
    else:
        score = sig["well_formed"]

    vetoes: list[str] = []
    if sig["well_formed"] == 0.0:
        score = min(score, MALFORMED_CAP)
        vetoes.append("malformed")
    if verdict is False:
        score = min(score, VERIFIER_CAP)
        vetoes.append("verifier_disagrees")
    return Confidence(score=score, signals=sig, vetoes=vetoes)