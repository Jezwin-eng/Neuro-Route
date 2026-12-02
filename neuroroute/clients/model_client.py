"""ModelClient: the single entry point for every LLM call in NeuroRoute.

Every call returns a CallResult
    {output, latency_ms, tokens_in, tokens_out, cost_proxy, confidence_signals, ...}
so cost/latency tracking is uniform across slots, baselines and the routed system.
"""

from __future__ import annotations

import re
from typing import Any, Protocol

from .cache import ResponseCache, make_key
from .config import Config, SlotConfig
from .cost import base_cost, swap_cost
from .tracker import Tracker
from .types import CallResult, ConfidenceSignals, RawResponse

_THINK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL)


class Backend(Protocol):
    def chat(self, model: str, messages: list[dict[str, str]], options: dict[str, Any],
             keep_alive: int | str | None = ..., fmt: Any = ..., think: bool | None = ...,
             want_logprobs: bool = ...) -> RawResponse: ...


def make_client(cfg: Config, use_disk_cache: bool = True, want_logprobs: bool = False) -> "ModelClient":
    """Standard wiring: Ollama backend + on-disk response cache + file-backed tracker."""
    from .ollama import OllamaBackend  # local import keeps ModelClient backend-agnostic

    backend = OllamaBackend(cfg.runtime.ollama_url, cfg.runtime.request_timeout_s)
    cache = ResponseCache(cfg.resolve_path(cfg.runtime.cache_path)) if use_disk_cache else None
    tracker = Tracker(cfg.resolve_path(cfg.runtime.trace_dir))
    return ModelClient(cfg, backend, cache=cache, tracker=tracker, want_logprobs=want_logprobs)


class ModelClient:
    def __init__(
        self,
        cfg: Config,
        backend: Backend,
        cache: ResponseCache | None = None,
        tracker: Tracker | None = None,
        want_logprobs: bool = False,
    ):
        self.cfg = cfg
        self.backend = backend
        self.cache = cache
        self.tracker = tracker or Tracker()
        self.want_logprobs = want_logprobs

    def generate(
        self,
        slot: str,
        prompt: str,
        system: str | None = None,
        schema: dict[str, Any] | str | None = None,
        max_new_tokens: int | None = None,
        temperature: float | None = None,
        seed: int | None = None,
        use_cache: bool = False,
    ) -> CallResult:
        """Run one generation on `slot`.

        schema: a JSON schema dict (or "json") for constrained output (planner use).
        use_cache: reuse/store the result. Intended for deterministic baselines.
        """
        s: SlotConfig = self.cfg.resolve(slot)
        rt = self.cfg.runtime

        messages: list[dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        options: dict[str, Any] = {
            "num_ctx": s.ctx,
            "num_predict": max_new_tokens or s.max_new_tokens,
            "temperature": rt.temperature if temperature is None else temperature,
            "seed": rt.seed if seed is None else seed,
        }
        if s.device == "cpu":
            options["num_gpu"] = 0  # force CPU inference

        key = make_key(s.name, messages, options, schema, s.think)
        if use_cache and self.cache is not None:
            hit = self.cache.get(key)
            if hit is not None:
                hit.slot = slot  # a verifier call may share weights with `large`
                self.tracker.record(hit)
                return hit

        raw = self.backend.chat(
            model=s.name, messages=messages, options=options, keep_alive=s.keep_alive,
            fmt=schema, think=s.think, want_logprobs=self.want_logprobs,
        )
        result = self._to_result(slot, s, raw)
        self.tracker.record(result)
        if use_cache and self.cache is not None:
            self.cache.put(key, result)
        return result

    # ------------------------------------------------------------------------------
    def _to_result(self, slot: str, s: SlotConfig, raw: RawResponse) -> CallResult:
        rt = self.cfg.runtime
        text = _THINK_RE.sub("", raw.text).strip()
        think_stripped = text != raw.text.strip()
        unterminated = "<think>" in text  # generation cut off inside the thinking block
        if unterminated:
            text = text.split("<think>", 1)[0].strip()

        tok_s = (raw.tokens_out / (raw.gen_ms / 1000.0)) if raw.gen_ms > 0 and raw.tokens_out else None
        cold = raw.load_ms > rt.cold_load_threshold_ms

        cost = base_cost(raw.tokens_in, raw.tokens_out, s.size_weight, rt.cost_w_in, rt.cost_w_out)
        meta: dict[str, Any] = dict(raw.meta)
        if think_stripped or unterminated:
            meta["think_stripped"] = True
        if unterminated:
            meta["think_unterminated"] = True  # output may be empty/partial: treat as low confidence
        if cold:
            rate = s.measured_tok_s or tok_s
            sw = swap_cost(raw.load_ms, rate, s.size_weight, rt.cost_w_out)
            if sw == 0.0:
                meta["swap_unpriced"] = True  # reload seen but no tok/s rate to convert it
            cost += sw
            meta["swap_cost"] = sw

        return CallResult(
            output=text,
            slot=slot,
            model=s.name,
            latency_ms=raw.total_ms,
            tokens_in=raw.tokens_in,
            tokens_out=raw.tokens_out,
            cost_proxy=cost,
            load_ms=raw.load_ms,
            gen_ms=raw.gen_ms,
            tok_per_s=tok_s,
            cold=cold,
            confidence_signals=ConfidenceSignals(mean_logprob=raw.mean_logprob),
            meta=meta,
        )
