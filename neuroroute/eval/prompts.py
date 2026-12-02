"""Fixed prompt templates for eval. They are part of the cache key: changing them
invalidates cached baselines, so settle them before running baselines on the test split."""

from __future__ import annotations

from .dataset import Query

SYSTEM_GENERAL = "You are a helpful, accurate assistant. Answer concisely, in at most five sentences."
SYSTEM_MATH = (
    "You are a careful math tutor. Work through the problem briefly, then finish with a "
    "final line of exactly this form: Answer: <number>"
)


def build_prompt(q: Query) -> tuple[str, str]:
    """Return (system, user_prompt) for a closed-book call (no retrieved context)."""
    if q.bucket == "reasoning":
        return SYSTEM_MATH, q.question
    return SYSTEM_GENERAL, q.question
