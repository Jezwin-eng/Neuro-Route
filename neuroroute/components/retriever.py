"""Retriever: Ollama embeddings (forced onto the CPU) + cosine top-k over a small corpus.

Passage embeddings are an offline index build, cached on disk and NOT counted in
per-query latency. The query embedding is never cached, so per-query retrieval
latency is always a real measurement.

Pure Python on purpose (no numpy): ~300 passages x 384 dims is ~10 ms per query.
Known limitation: all-minilm truncates long inputs, so a long passage is indexed by
its beginning only. Check recall@k (scripts/run_pipelines.py prints it) before trusting it.
"""

from __future__ import annotations

import hashlib
import json
import math
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..clients.cost import base_cost
from ..clients.types import CallResult, ConfidenceSignals


def _norm(v: list[float]) -> list[float]:
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


class Embedder:
    """`backend` must provide embed(model, inputs, options, keep_alive) -> (vectors, tokens, ms)."""

    def __init__(self, backend: Any, name: str, cache_path: str | Path = ":memory:",
                 batch: int = 32, keep_alive: int | str = -1):
        self.backend, self.name, self.batch, self.keep_alive = backend, name, batch, keep_alive
        if str(cache_path) != ":memory:":
            Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(cache_path))
        self.db.execute("CREATE TABLE IF NOT EXISTS emb (key TEXT PRIMARY KEY, vec TEXT)")
        self.db.commit()
        self.options = {"num_gpu": 0}   # CPU only

    def _key(self, text: str) -> str:
        return hashlib.sha256(f"{self.name}\n{text}".encode("utf-8")).hexdigest()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float] | None] = [None] * len(texts)
        missing: list[int] = []
        for i, t in enumerate(texts):
            row = self.db.execute("SELECT vec FROM emb WHERE key=?", (self._key(t),)).fetchone()
            if row:
                out[i] = json.loads(row[0])
            else:
                missing.append(i)
        for s in range(0, len(missing), self.batch):
            idx = missing[s:s + self.batch]
            vecs, _, _ = self.backend.embed(self.name, [texts[i] for i in idx], self.options, self.keep_alive)
            for i, v in zip(idx, vecs):
                v = _norm(v)
                out[i] = v
                self.db.execute("INSERT OR REPLACE INTO emb VALUES (?,?)", (self._key(texts[i]), json.dumps(v)))
            self.db.commit()
        return out  # type: ignore[return-value]

    def embed_query(self, text: str) -> tuple[list[float], int, float]:
        vecs, tokens, ms = self.backend.embed(self.name, [text], self.options, self.keep_alive)
        return _norm(vecs[0]), tokens or max(1, len(text) // 4), ms


@dataclass
class Hit:
    id: str
    text: str
    score: float


class Retriever:
    def __init__(self, embedder: Embedder, passages: list[dict[str, Any]],
                 size_weight: float = 0.022, w_in: float = 0.1, w_out: float = 1.0):
        self.embedder, self.passages = embedder, passages
        self.size_weight, self.w_in, self.w_out = size_weight, w_in, w_out
        self.vecs = embedder.embed_documents([p["text"] for p in passages])

    @classmethod
    def from_config(cls, cfg: Any, backend: Any, corpus_path: str | Path | None = None) -> "Retriever":
        path = Path(corpus_path) if corpus_path else cfg.resolve_path("data/corpus/passages.jsonl")
        passages = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
        emb = Embedder(backend, cfg.embedder.name, cfg.resolve_path("data/cache/embeddings.sqlite"))
        return cls(emb, passages, cfg.embedder.size_weight, cfg.runtime.cost_w_in, cfg.runtime.cost_w_out)

    def search(self, query: str, k: int = 3) -> tuple[list[Hit], CallResult]:
        """Return (top-k hits, a CallResult node so the retrieval cost/latency is traced)."""
        hits, node, _ = self.search_with_vec(query, k)
        return hits, node

    def search_with_vec(self, query: str, k: int = 3) -> tuple[list[Hit], CallResult, list[float]]:
        """Like search(), plus the normalized query embedding (the gate reuses it, so one embedding per query)."""
        t0 = time.perf_counter()
        qv, tokens, _ = self.embedder.embed_query(query)
        scores = [sum(a * b for a, b in zip(qv, v)) for v in self.vecs]
        top = sorted(range(len(scores)), key=lambda i: -scores[i])[:k]
        hits = [Hit(self.passages[i]["id"], self.passages[i]["text"], scores[i]) for i in top]
        ms = (time.perf_counter() - t0) * 1000.0
        node = CallResult(
            output=json.dumps([h.id for h in hits]), slot="retriever", model=self.embedder.name,
            latency_ms=ms, tokens_in=tokens, tokens_out=0,
            cost_proxy=base_cost(tokens, 0, self.size_weight, self.w_in, self.w_out),
            confidence_signals=ConfidenceSignals(retrieval_top_sim=hits[0].score if hits else None),
            meta={"ids": [h.id for h in hits], "scores": [round(h.score, 4) for h in hits]},
        )
        return hits, node, qv