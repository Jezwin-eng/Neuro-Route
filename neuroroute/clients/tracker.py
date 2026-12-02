"""Per-query trace: every node call is recorded, totals are derived from the nodes."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

from .types import CallResult


@dataclass
class QueryTrace:
    query_id: str
    nodes: list[CallResult] = field(default_factory=list)
    started: float = field(default_factory=time.time)

    # The executor runs nodes sequentially, so latencies add up.
    @property
    def latency_ms(self) -> float:
        return sum(n.latency_ms for n in self.nodes)

    @property
    def cost_proxy(self) -> float:
        return sum(n.cost_proxy for n in self.nodes)

    @property
    def tokens_in(self) -> int:
        return sum(n.tokens_in for n in self.nodes)

    @property
    def tokens_out(self) -> int:
        return sum(n.tokens_out for n in self.nodes)

    @property
    def swap_ms(self) -> float:
        return sum(n.load_ms for n in self.nodes if n.cold)

    def summary(self) -> dict:
        return {
            "query_id": self.query_id,
            "n_nodes": len(self.nodes),
            "latency_ms": round(self.latency_ms, 1),
            "cost_proxy": round(self.cost_proxy, 2),
            "tokens_in": self.tokens_in,
            "tokens_out": self.tokens_out,
            "swap_ms": round(self.swap_ms, 1),
            "slots": [n.slot for n in self.nodes],
        }

    def to_dict(self) -> dict:
        d = self.summary()
        d["nodes"] = [n.to_dict() for n in self.nodes]
        return d


class Tracker:
    """Collects CallResults into QueryTraces and appends finished traces to JSONL."""

    def __init__(self, trace_dir: str | Path | None = None):
        self.trace_dir = Path(trace_dir) if trace_dir else None
        self.current = QueryTrace("adhoc")

    def begin(self, query_id: str) -> QueryTrace:
        self.current = QueryTrace(query_id)
        return self.current

    def record(self, result: CallResult) -> None:
        self.current.nodes.append(result)

    def end(self, log_name: str = "traces.jsonl") -> QueryTrace:
        done = self.current
        if self.trace_dir is not None:
            self.trace_dir.mkdir(parents=True, exist_ok=True)
            with open(self.trace_dir / log_name, "a", encoding="utf-8") as f:
                f.write(json.dumps(done.to_dict(), ensure_ascii=False) + "\n")
        self.current = QueryTrace("adhoc")
        return done
