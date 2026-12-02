"""Cost proxy. There is no cloud bill, so cost is a proxy and must be reported as one.

Unit: "B-token-equivalents" = billions of parameters x weighted tokens.

    base = (tokens_in * w_in + tokens_out * w_out) * size_weight

A model reload (cold start or medium<->large swap) is measured in seconds, which
cannot be added to a token count directly. It is converted by valuing the load time
as if the model had spent it generating at its own measured rate:

    swap = load_seconds * tok_per_s * w_out * size_weight

Wall-clock latency is always reported separately and is the ground truth for speed.
"""

from __future__ import annotations


def base_cost(tokens_in: int, tokens_out: int, size_weight: float, w_in: float, w_out: float) -> float:
    return (tokens_in * w_in + tokens_out * w_out) * size_weight


def swap_cost(load_ms: float, tok_per_s: float | None, size_weight: float, w_out: float) -> float:
    """Cost of a reload, in the same unit as base_cost. 0 if the rate is unknown."""
    if load_ms <= 0 or not tok_per_s:
        return 0.0
    return (load_ms / 1000.0) * tok_per_s * w_out * size_weight
