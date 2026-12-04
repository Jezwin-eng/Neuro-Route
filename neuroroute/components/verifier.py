"""Verifier: a separate ROLE (own prompt, structured output) that checks an answer.

By default it runs on the same weights as the `large` slot (models.yaml). That is a
weaker check than an independent model, so its catch rate and false-alarm rate are
measured, not assumed (see scripts/run_pipelines.py).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from ..clients import CallResult, ModelClient

VERIFIER_SCHEMA = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": ["agree", "disagree"]},
        "score": {"type": "number"},
        "reason": {"type": "string"},
    },
    "required": ["verdict", "score", "reason"],
}


@dataclass
class Verdict:
    agree: bool | None       # None = unparseable
    score: float | None      # confidence that the answer is correct, 0..1
    reason: str = ""


def parse_verdict(text: str) -> Verdict:
    d: Any = None
    try:
        d = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        m = re.search(r"\{.*\}", text or "", re.S)
        if m:
            try:
                d = json.loads(m.group(0))
            except json.JSONDecodeError:
                d = None
    if not isinstance(d, dict):
        return Verdict(None, None, "unparseable")
    verdict = str(d.get("verdict", "")).strip().lower()
    agree = True if verdict == "agree" else False if verdict == "disagree" else None
    try:
        score = min(1.0, max(0.0, float(d.get("score"))))
    except (TypeError, ValueError):
        score = None
    return Verdict(agree, score, str(d.get("reason", ""))[:300])


def build_prompt(client: ModelClient, question: str, answer: str, evidence: str = "") -> str:
    cfg = client.cfg
    tmpl = cfg.resolve_path(cfg.slots["verifier"].prompt).read_text(encoding="utf-8")
    return tmpl.format(question=question, evidence=evidence.strip() or "(none)", answer=answer)


def verify_answer(client: ModelClient, question: str, answer: str, evidence: str = "",
                  use_cache: bool = True) -> tuple[Verdict, CallResult]:
    prompt = build_prompt(client, question, answer, evidence)
    r = client.generate("verifier", prompt, schema=VERIFIER_SCHEMA, max_new_tokens=120, use_cache=use_cache)
    v = parse_verdict(r.output)
    r.confidence_signals.verifier_agree = v.score
    return v, r