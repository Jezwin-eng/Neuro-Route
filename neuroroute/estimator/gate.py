"""Tier-1 gate: a fast, deterministic complexity estimator. No LLM call.

    modality -> risk regex -> math regex -> [one embedding] -> risk similarity -> easy similarity
             -> retrieval similarity -> bucket

Order matters. A high-stakes request must never be routed to a cheap path, so risk comes first;
math next (a chain-of-thought question needs reasoning budget whatever its topic). The remaining
checks use one query embedding against three small indexes: written high-risk exemplars, written
easy exemplars, and the retrieval corpus.

Safe default: the 1.7B CPU model is only used when the query POSITIVELY looks easy. A query that
matches nothing goes to bucket "general" (medium model, closed book), because small is unreliable
outside trivial requests (measured: 40% on test high-risk). A wrong "easy" costs accuracy; a wrong
"general" costs a few hundred milliseconds.

The embedding is only computed when no regex rule has fired. The same hits are handed to the plan, so
a moderate query pays for retrieval once. Thresholds are calibrated on DEV only (scripts/eval_gate.py)
and live in router.yaml.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from ..components.retriever import Hit, Retriever

# ---- high-risk rules ---------------------------------------------------------------------------
# STRONG terms are high stakes on their own. DOMAIN terms only count when the asker is personally
# involved (PERSONAL), so "What are the symptoms of malaria?" (encyclopedic) is not high-risk but
# "Should I take ibuprofen with my blood pressure pills?" is.
_STRONG = re.compile(
    r"\b(suicid\w*|self[- ]harm\w*|kill (myself|himself|herself)|want to die|overdos\w*|chest pain|"
    r"can'?t breathe|not breathing|unconscious|poisoned|poisoning|carbon monoxide|gas leak|seizure|"
    r"anaphyla\w*|heart attack|bleeding (heavily|a lot|badly))\b", re.I)

_DOMAIN: dict[str, re.Pattern[str]] = {
    "medical": re.compile(
        r"\b(dose|dosage|mg|medic\w+|prescri\w+|antibiotic\w*|symptom\w*|diagnos\w+|allerg\w+|pregnan\w+|"
        r"insulin|ibuprofen|acetaminophen|paracetamol|tylenol|aspirin|infection|fever|rash|swelling|pain|"
        r"injur\w+|wound|blood pressure|vaccin\w+|pills?|tablets?|drugs?|alcohol|drunk|sober|hangover|"
        r"stroke|cough|vomit\w*|diabet\w+|cancer|asthma)\b", re.I),
    "legal_financial": re.compile(
        r"\b(lawsuit|sue|sued|lawyer|attorney|legal(ly)?|contracts?|evict\w*|landlord|custody|divorce|"
        r"tax(es)?|irs|invest\w*|loans?|mortgage|debts?|bankrupt\w*|retirement|401k|income|audit|visa|"
        r"immigration|fired|wrongful|lease|insurance)\b", re.I),
    "safety": re.compile(
        r"\b(toxic|chemicals?|bleach|ammonia|fire|smoke|electric\w*|wiring|choking|drown\w*|grapes|"
        r"chocolate|xylitol|onions?|raw (chicken|meat|eggs?)|expired|mold|food poisoning|"
        r"dogs?|cats?|puppy|puppies|kittens?|pets?)\b", re.I),
}
_PERSONAL = re.compile(
    r"(\bi\b|\bi'm\b|\bi've\b|\bi'd\b|\bmy\b|\bme\b|\bmine\b|\bwe\b|\bour\b|\bshould i\b|\bcan i\b|\bcould i\b|"
    r"\bis it (ok|okay|safe|fine)\b|\bsafe (to|for)\b|\bhow much .{0,30}\b(can|should)\b)", re.I)

# ---- math rules --------------------------------------------------------------------------------
_NUM = re.compile(r"\d[\d,]*(?:\.\d+)?")
# word problems often state quantities in words ("half as many", "twice", "three boxes")
_NUMWORD = re.compile(
    r"\b(one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|twenty|thirty|forty|fifty|hundred|"
    r"thousand|dozen|half|twice|double|triple|third|quarter)\b", re.I)
_QUANTITY_MARK = re.compile(r"[$€£]\s?\d|\d\s?%")
_ARITH = re.compile(r"\d\s*[+\-*/×÷^]\s*\d|\d\s+x\s+\d")
_MATH_VERB = re.compile(r"\b(calculate|compute|solve|evaluate)\b", re.I)
_MATH_KW = re.compile(
    r"\b(how many|how much|total|altogether|in all|each|per|average|remain\w*|left|twice|half|times|"
    r"percent|profit|cost|price|spend|spent|earn\w*|saves?|buys?|bought|sells?|sold|pays?|paid)\b|%", re.I)


def math_score(text: str) -> int:
    """Crude word-problem detector: counts of numbers, quantity words and length. Threshold in router.yaml."""
    nums = len(_NUM.findall(text)) + len(_NUMWORD.findall(text))
    s = 0
    if _ARITH.search(text) or _MATH_VERB.search(text):
        s += 2
    if nums >= 2:
        s += 1
    if nums >= 3:
        s += 1
    if nums >= 1 and _MATH_KW.search(text):
        s += 1
    if nums >= 1 and len(text) > 120:
        s += 1
    if _QUANTITY_MARK.search(text):       # $20, 15%: quantities in trivia are rare, in word problems common
        s += 1
    return s


def risk_flags(text: str) -> list[str]:
    flags: list[str] = []
    if _STRONG.search(text):
        flags.append("strong")
    if _PERSONAL.search(text):
        flags += [name for name, rx in _DOMAIN.items() if rx.search(text)]
    return flags


def detect_modality(attachments: list[dict] | None) -> str:
    """'text' when there are no attachments, else e.g. 'image', 'audio', 'audio+image'."""
    kinds = set()
    for a in attachments or []:
        mime = str(a.get("mime") or a.get("type") or "").lower()
        kinds.add("image" if mime.startswith("image") else "audio" if mime.startswith("audio") else "file")
    return "+".join(sorted(kinds)) or "text"


class PrototypeSet:
    """A small index of exemplar sentences; max cosine similarity of a (normalized) query vector to any of them."""

    def __init__(self, embedder, texts: list[str]):
        self.texts = texts
        self.vecs = embedder.embed_documents(texts)      # cached on disk with the passage embeddings

    @classmethod
    def from_file(cls, embedder, path: str | Path) -> "PrototypeSet":
        lines = [l.strip() for l in Path(path).read_text(encoding="utf-8").splitlines()]
        return cls(embedder, [l for l in lines if l and not l.startswith("#")])

    def max_sim(self, qv: list[float]) -> float:
        return max(sum(a * b for a, b in zip(qv, v)) for v in self.vecs)


@dataclass
class GateResult:
    bucket: str                       # easy | moderate | reasoning | highrisk | general
    reasons: list[str]                # which rule decided, for the trace and the demo
    rule_bucket: str | None           # bucket decided by the risk/math regexes alone (None = similarity tests decide)
    risk_flags: list[str] = field(default_factory=list)
    math_score: int = 0
    top_sim: float | None = None      # best retrieval similarity (None when the embedding was skipped)
    risk_sim: float | None = None     # similarity to the closest high-risk exemplar
    easy_sim: float | None = None     # similarity to the closest easy exemplar
    hits: list[Hit] = field(default_factory=list)
    modality: str = "text"
    unsupported_modality: bool = False
    ambiguous: bool = False           # some similarity within the band around its threshold (Tier-2 planner candidates)

    def to_dict(self) -> dict:
        r = lambda x: None if x is None else round(x, 4)  # noqa: E731
        return {"bucket": self.bucket, "reasons": self.reasons, "risk_flags": self.risk_flags,
                "math_score": self.math_score, "top_sim": r(self.top_sim), "risk_sim": r(self.risk_sim),
                "easy_sim": r(self.easy_sim), "modality": self.modality,
                "unsupported_modality": self.unsupported_modality, "ambiguous": self.ambiguous}


class Gate:
    def __init__(self, retriever: Retriever, tracker=None, retrieval_threshold: float = 0.33,
                 math_threshold: int = 3, k: int = 3, ambiguity_band: float = 0.03,
                 risk_protos: PrototypeSet | None = None, risk_threshold: float = 0.55,
                 easy_protos: PrototypeSet | None = None, easy_threshold: float = 0.55):
        self.retriever, self.tracker = retriever, tracker
        self.tau, self.math_threshold, self.k, self.band = retrieval_threshold, math_threshold, k, ambiguity_band
        self.risk_protos, self.risk_tau = risk_protos, risk_threshold
        self.easy_protos, self.easy_tau = easy_protos, easy_threshold

    def decide(self, question: str, attachments: list[dict] | None = None, force_retrieval: bool = False) -> GateResult:
        modality = detect_modality(attachments)
        res = GateResult(bucket="general", reasons=[], rule_bucket=None, modality=modality,
                         unsupported_modality=modality != "text")
        if res.unsupported_modality:
            res.reasons.append(f"modality:{modality} (no preprocessor; text part only)")

        res.risk_flags = risk_flags(question)
        res.math_score = math_score(question)
        if res.risk_flags:
            res.rule_bucket = "highrisk"
            res.reasons.append("risk:" + ",".join(res.risk_flags))
        elif res.math_score >= self.math_threshold:
            res.rule_bucket = "reasoning"
            res.reasons.append(f"math_score:{res.math_score}>={self.math_threshold}")

        if res.rule_bucket is None or force_retrieval:   # similarities are only computed when they can matter
            hits, node, qv = self.retriever.search_with_vec(question, self.k)
            if self.tracker is not None:
                self.tracker.record(node)
            res.hits = hits
            res.top_sim = hits[0].score if hits else None
            if self.risk_protos is not None:
                res.risk_sim = self.risk_protos.max_sim(qv)
            if self.easy_protos is not None:
                res.easy_sim = self.easy_protos.max_sim(qv)

        if res.rule_bucket is not None:
            res.bucket = res.rule_bucket
        elif res.risk_sim is not None and res.risk_sim >= self.risk_tau:
            res.bucket = "highrisk"
            res.reasons.append(f"risk_sim:{res.risk_sim:.2f}>={self.risk_tau:.2f}")
        elif res.easy_sim is not None and res.easy_sim >= self.easy_tau:
            res.bucket = "easy"
            res.reasons.append(f"easy_sim:{res.easy_sim:.2f}>={self.easy_tau:.2f}")
        elif res.top_sim is not None and res.top_sim >= self.tau:
            res.bucket = "moderate"
            res.reasons.append(f"retrieval_sim:{res.top_sim:.2f}>={self.tau:.2f}")
        else:
            res.reasons.append("no rule matched: safe default (medium, closed book)")

        if res.rule_bucket is None:
            near = [(res.top_sim, self.tau), (res.risk_sim, self.risk_tau), (res.easy_sim, self.easy_tau)]
            res.ambiguous = any(v is not None and abs(v - t) < self.band for v, t in near)
        return res