"""Minimal Ollama HTTP backend (stdlib only). Talks to /api/chat, /api/tags, /api/ps."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from typing import Any

from .types import RawResponse


class BackendError(RuntimeError):
    pass


class OllamaBackend:
    def __init__(self, base_url: str = "http://localhost:11434", timeout_s: float = 600.0):
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s

    # -- low level -----------------------------------------------------------------
    def _request(self, path: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        url = self.base_url + path
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        req = urllib.request.Request(
            url, data=data, headers={"Content-Type": "application/json"},
            method="POST" if payload is not None else "GET",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as r:
                return json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", errors="replace")
            if e.code == 404:
                raise BackendError(f"Ollama returned 404 for {path}: {body.strip()} "
                                   f"(model not pulled? try `ollama pull <model>`)") from e
            raise BackendError(f"Ollama HTTP {e.code} for {path}: {body.strip()}") from e
        except urllib.error.URLError as e:
            raise BackendError(f"Cannot reach Ollama at {self.base_url} ({e.reason}). "
                               f"Is `ollama serve` running?") from e

    # -- API ------------------------------------------------------------------------
    def list_models(self) -> list[str]:
        return [m["name"] for m in self._request("/api/tags").get("models", [])]

    def version(self) -> str:
        return str(self._request("/api/version").get("version", "unknown"))

    def embed(self, model: str, inputs: list[str], options: dict[str, Any] | None = None,
            keep_alive: int | str | None = None) -> tuple[list[list[float]], int, float]:
        """Embed texts. Returns (vectors, prompt_token_count, wall_ms)."""
        payload: dict[str, Any] = {"model": model, "input": inputs}
        if options:
            payload["options"] = options
        if keep_alive is not None:
            payload["keep_alive"] = keep_alive
        t0 = time.perf_counter()
        resp = self._request("/api/embed", payload)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        return resp["embeddings"], int(resp.get("prompt_eval_count", 0)), wall_ms

    def ps(self) -> list[dict[str, Any]]:
        """Currently loaded models; `size_vram` > 0 means (part of) it is on the GPU."""
        return self._request("/api/ps").get("models", [])

    def chat(
        self,
        model: str,
        messages: list[dict[str, str]],
        options: dict[str, Any],
        keep_alive: int | str | None = None,
        fmt: Any = None,
        think: bool | None = None,
        want_logprobs: bool = False,
    ) -> RawResponse:
        payload: dict[str, Any] = {"model": model, "messages": messages, "stream": False, "options": options}
        if keep_alive is not None:
            payload["keep_alive"] = keep_alive
        if fmt is not None:
            payload["format"] = fmt          # "json" or a JSON schema dict
        if think is not None:
            payload["think"] = think         # honoured by Ollama versions that support it
        if want_logprobs:
            payload["logprobs"] = True       # ignored by versions that do not support it

        t0 = time.perf_counter()
        resp = self._request("/api/chat", payload)
        wall_ms = (time.perf_counter() - t0) * 1000.0

        ns = 1e-6
        load_ms = resp.get("load_duration", 0) * ns
        gen_ms = (resp.get("prompt_eval_duration", 0) + resp.get("eval_duration", 0)) * ns
        return RawResponse(
            text=(resp.get("message") or {}).get("content", ""),
            tokens_in=int(resp.get("prompt_eval_count", 0)),
            tokens_out=int(resp.get("eval_count", 0)),
            total_ms=wall_ms,
            load_ms=load_ms,
            gen_ms=gen_ms,
            mean_logprob=_mean_logprob(resp),
            meta={"eval_ms": resp.get("eval_duration", 0) * ns, "done_reason": resp.get("done_reason")},
        )


def _mean_logprob(resp: dict[str, Any]) -> float | None:
    """Mean token logprob if the server returned any; otherwise None (never invented)."""
    lps = resp.get("logprobs")
    if not isinstance(lps, list) or not lps:
        return None
    vals = [e.get("logprob") for e in lps if isinstance(e, dict) and isinstance(e.get("logprob"), (int, float))]
    return sum(vals) / len(vals) if vals else None
