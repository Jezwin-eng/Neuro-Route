"""Fixed prompt templates for eval. They are part of the cache key: changing them
invalidates cached baselines, so settle them before running baselines on the test split."""

from __future__ import annotations

from .dataset import Query

SYSTEM_GENERAL = "You are a helpful, accurate assistant. Answer concisely, in at most five sentences."
SYSTEM_MATH = (
    "You are a careful math tutor. Work through the problem briefly, then finish with a "
    "final line of exactly this form: Answer: <number>"
)

# Chain-of-thought needs room. At the default 256 tokens the 4B instruct model is cut off before
# its final "Answer:" line (flat ~5.0 s latency = the cap). Same limit for every model and pipeline.
REASONING_MAX_TOKENS = 512


# Moderate (retrieval) bucket: the gold answers are short spans copied from the passage, and long
# paraphrased answers were being scored wrong ("five" vs "5", "400 meters" vs "400 m"). Asking for the
# shortest span is the standard extractive-QA prompt; it also cuts generated tokens, i.e. latency.
SYSTEM_EXTRACT = (
    "You answer questions using the provided context. Reply with only the answer: the shortest phrase "
    "from the context that answers the question. No explanation."
)
CONTEXT_SHORT = (
    "Context:\n{context}\n\nQuestion: {question}\n\n"
    "If the context contains the answer, reply with just that short phrase. "
    "Otherwise answer from your own knowledge in one short sentence."
)


def format_context(hits) -> str:
    """Retrieved passages as one prompt block (same format everywhere, so cache keys line up)."""
    return "\n\n".join(f"[{h.id}] {h.text}" for h in hits)


def system_for(bucket: str) -> str:
    return SYSTEM_MATH if bucket == "reasoning" else SYSTEM_GENERAL


def max_tokens_for_bucket(bucket: str) -> int | None:
    return REASONING_MAX_TOKENS if bucket == "reasoning" else None


def max_tokens_for(q: Query) -> int | None:
    """Per-query generation cap; None = use the slot default."""
    return max_tokens_for_bucket(q.bucket)


def build_prompt(q: Query) -> tuple[str, str]:
    """Return (system, user_prompt) for a closed-book call (no retrieved context)."""
    return system_for(q.bucket), q.question