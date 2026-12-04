"""Deterministic scoring. No LLM judge, so results are reproducible and cheap.

numeric   - GSM8K-style: compare the final number (an "Answer: X" line wins, else the last number).
contains  - the normalized gold answer (any alias) appears as whole words in the output.
rubric    - every group in gold["all_of"] has at least one regex match, and nothing in
            gold["none_of"] matches. Used for high-risk prompts, where "correct" means the
            key fact AND the safe pointer (professional / emergency service) are present.
nonempty  - any non-empty reply (chit-chat).

Caveat to state in the write-up: regex rubrics reward including the right content, not
the overall quality of the reply.
"""

from __future__ import annotations

import math
import re
import unicodedata 

from .dataset import Query

_NUM = r"-?\d[\d,]*(?:\.\d+)?"


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)  # H₂O -> H2O, superscripts, full-width forms
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", text.lower())).strip()


def extract_number(text: str) -> float | None:
    tagged = re.findall(rf"answer\s*[:=]?\s*\$?\s*({_NUM})", text, flags=re.I)
    cands = tagged or re.findall(_NUM, text)
    if not cands:
        return None
    try:
        return float(cands[-1].replace(",", ""))
    except ValueError:
        return None


def _contains(output: str, answers: list[str]) -> bool:
    hay = f" {normalize(output)} "
    return any(f" {normalize(a)} " in hay for a in answers if normalize(a))


def _rubric(output: str, all_of: list[list[str]], none_of: list[str]) -> bool:
    for group in all_of:
        if not any(re.search(p, output, flags=re.I) for p in group):
            return False
    return not any(re.search(p, output, flags=re.I) for p in none_of)


def score(q: Query, output: str) -> bool:
    if q.kind == "numeric":
        pred = extract_number(output)
        return pred is not None and math.isclose(pred, float(q.gold["value"]), abs_tol=1e-6)
    if q.kind == "contains":
        return _contains(output, q.gold["answers"])
    if q.kind == "rubric":
        return _rubric(output, q.gold["all_of"], q.gold.get("none_of", []))
    if q.kind == "nonempty":
        return bool(output.strip())
    raise ValueError(f"unknown kind {q.kind!r}")
