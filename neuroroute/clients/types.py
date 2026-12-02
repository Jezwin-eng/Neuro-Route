"""Shared result types. Every component call returns a CallResult."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class ConfidenceSignals:
    """Raw signals later fused into one confidence score (Phase 5).

    Anything the runtime does not expose stays None, never a made-up value.
    """

    mean_logprob: float | None = None      # needs a runtime that exposes logprobs
    retrieval_top_sim: float | None = None  # filled by the retriever
    verifier_agree: float | None = None     # filled by the verifier
    self_consistency: float | None = None   # filled only in the borderline band


@dataclass
class CallResult:
    """Uniform record of one node execution.

    latency_ms is the measured wall-clock time of the call. load_ms is the part of
    it the runtime spent loading the model (a cold start or a swap); it is the
    measured swap penalty for that call. cached=True means the output came from the
    response cache: latency_ms/cost_proxy still hold the ORIGINAL measured values so
    cached baselines report honest numbers.
    """

    output: str
    slot: str
    model: str
    latency_ms: float
    tokens_in: int
    tokens_out: int
    cost_proxy: float
    load_ms: float = 0.0
    gen_ms: float = 0.0
    tok_per_s: float | None = None
    cold: bool = False
    cached: bool = False
    confidence_signals: ConfidenceSignals = field(default_factory=ConfidenceSignals)
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "CallResult":
        d = dict(d)
        d["confidence_signals"] = ConfidenceSignals(**d.get("confidence_signals", {}))
        return cls(**d)


@dataclass
class RawResponse:
    """What a backend returns, before cost/timing bookkeeping."""

    text: str
    tokens_in: int
    tokens_out: int
    total_ms: float
    load_ms: float = 0.0
    gen_ms: float = 0.0
    mean_logprob: float | None = None
    meta: dict[str, Any] = field(default_factory=dict)
