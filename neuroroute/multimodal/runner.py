"""Runs a validated plan: dependency order grouped by model, a verifier and a short escalation ladder per node, a
latency budget, and a trace in the same format as the text lane (so one table shows both).

Tools are attached here as ``Tool(spec, run, verify)``. The runner never trusts a tool: any exception becomes a failed
node, downstream nodes are skipped, and the job still returns whatever finished.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from ..clients.tracker import QueryTrace, Tracker
from ..clients.types import CallResult
from .graph import Plan, schedule
from .guard import scan
from .registry import Registry, ToolSpec


class ToolError(Exception):
    """A tool could not produce an output (bad input, timeout, missing model). The message is shown to the user."""


@dataclass
class Value:
    type: str                          # text | image | audio | video | document
    text: str | None = None
    path: Path | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    def short(self, n: int = 200) -> str:
        if self.text is not None:
            return self.text if len(self.text) <= n else self.text[:n] + "..."
        return str(self.path) if self.path else ""


@dataclass
class ToolResult:
    value: Value
    latency_ms: float | None = None    # None: the runner uses measured wall-clock time
    model: str = ""
    tokens_in: int = 0
    tokens_out: int = 0
    cost_proxy: float = 0.0
    load_ms: float = 0.0
    cold: bool = False
    cached: bool = False
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class ToolContext:
    workdir: Path
    extras: dict[str, Any] = field(default_factory=dict)   # e.g. the text router, the Ollama client
    timeout_s: float = 300.0


@dataclass
class Tool:
    spec: ToolSpec
    run: Callable[[ToolContext, list[Value], dict[str, Any], str], ToolResult]
    verify: Callable[[ToolContext, list[Value], dict[str, Any], Value], float | None] | None = None


@dataclass
class NodeRecord:
    id: str
    tool: str
    status: str = "pending"            # pending | passed | low_confidence | failed | skipped
    stop_reason: str = ""              # confidence_passed | no_verifier | top_of_ladder | max_escalations | budget_exhausted | error | upstream_failed
    variant: str = ""
    score: float | None = None
    latency_ms: float = 0.0
    attempts: list[dict[str, Any]] = field(default_factory=list)
    error: str = ""
    flags: list[dict[str, str]] = field(default_factory=list)      # injection-looking text found in this node's file-derived output

    def to_dict(self) -> dict[str, Any]:
        return {k: getattr(self, k) for k in ("id", "tool", "status", "stop_reason", "variant", "score", "latency_ms", "attempts", "error", "flags")}


@dataclass
class JobResult:
    ok: bool
    stop_reason: str                   # plan_complete | node_failed | budget_exhausted
    outputs: list[Value]
    nodes: list[NodeRecord]
    trace: QueryTrace
    notes: list[str] = field(default_factory=list)
    gpu_ms: float = 0.0
    values: dict[str, Value] = field(default_factory=dict)      # every node's output by node id (not only the declared outputs)

    @property
    def latency_ms(self) -> float:
        return self.trace.latency_ms

    def rows(self) -> list[dict[str, Any]]:
        return [{"node": n.id, "tool": n.tool, "status": n.status, "variant": n.variant,
                 "score": None if n.score is None else round(n.score, 2), "latency ms": round(n.latency_ms),
                 "why it stopped": (n.error or n.stop_reason) if n.status == "failed" else n.stop_reason}
                for n in self.nodes]


class GraphRunner:
    def __init__(self, registry: Registry, tools: dict[str, Tool], tracker: Tracker | None = None,
                 max_escalations: int = 1):
        self.registry, self.tools = registry, tools
        self.tracker = tracker or Tracker()
        self.max_escalations = max_escalations

    def run(self, plan: Plan, files: dict[str, Value], ctx: ToolContext, budget_ms: float | None = None,
            job_id: str = "job", log_name: str = "multimodal.jsonl", preset: dict[str, Value] | None = None) -> JobResult:
        budget = budget_ms if budget_ms is not None else plan.budget_ms
        trace = self.tracker.begin(job_id)
        values: dict[str, Value] = dict(preset or {})        # results that already exist (the perception stage) can be inputs
        records: dict[str, NodeRecord] = {n.id: NodeRecord(n.id, n.tool) for n in plan.nodes}
        order = schedule(plan, self.registry)
        gpu_ms = 0.0
        stop = "plan_complete"
        halted = False
        for node in order:
            rec = records[node.id]
            spec = self.registry[node.tool]
            ins: list[Value] = []
            blocked = False
            for ref in node.inputs:
                v = files.get(ref[5:]) if ref.startswith("file:") else values.get(ref)
                if v is None:
                    blocked = True
                    break
                ins.append(v)
            if blocked:
                rec.status, rec.stop_reason = "skipped", "upstream_failed"
                continue
            if halted or (budget is not None and trace.latency_ms >= budget):
                halted = True
                stop = "budget_exhausted"
                rec.status, rec.stop_reason = "skipped", "budget_exhausted"
                continue
            out = self._run_node(node, spec, ins, ctx, rec, budget, trace)
            if out is None:
                stop = "node_failed" if stop == "plan_complete" else stop
                continue
            values[node.id] = out
            if spec.group.startswith("gpu"):
                gpu_ms += rec.latency_ms
        done = self.tracker.end(log_name)
        outputs = [values[o] for o in plan.outputs if o in values]
        ok = len(outputs) == len(plan.outputs)
        return JobResult(ok, stop, outputs, [records[n.id] for n in plan.nodes], done, list(plan.notes), gpu_ms,
                         {k: v for k, v in values.items() if k not in (preset or {})})

    def _run_node(self, node, spec: ToolSpec, ins, ctx, rec: NodeRecord, budget, trace) -> Value | None:
        tool = self.tools.get(node.tool)
        if tool is None:
            rec.status, rec.error, rec.stop_reason = "failed", f"tool '{node.tool}' is not installed", "error"
            return None
        variants = list(spec.ladder)[: self.max_escalations + 1]
        best: tuple[float, Value, str] | None = None
        stop = ""
        last_err = ""
        for i, variant in enumerate(variants):
            if i > 0 and budget is not None and trace.latency_ms + spec.est_ms > budget:
                stop = "budget_exhausted"
                break
            t0 = time.perf_counter()
            ctx.extras["time_left_ms"] = None if budget is None else max(0.0, budget - trace.latency_ms)       # a tool with its own inner loop reads this
            try:
                res = tool.run(ctx, ins, node.params, variant)
            except ToolError as e:
                last_err = str(e)
                rec.attempts.append({"variant": variant, "error": last_err})
                continue
            except Exception as e:  # noqa: BLE001  a tool must never take the job down
                last_err = f"{e.__class__.__name__}: {e}"
                rec.attempts.append({"variant": variant, "error": last_err})
                continue
            wall = (time.perf_counter() - t0) * 1000
            lat = wall if res.latency_ms is None else res.latency_ms
            self.tracker.record(CallResult(output=res.value.short(500), slot=node.tool, model=res.model or variant,
                                           latency_ms=lat, tokens_in=res.tokens_in, tokens_out=res.tokens_out,
                                           cost_proxy=res.cost_proxy, load_ms=res.load_ms, cold=res.cold,
                                           cached=res.cached, meta={"node": node.id, "variant": variant, **res.meta}))
            rec.latency_ms += lat
            score, verr = None, ""
            if tool.verify is not None and spec.threshold > 0:
                v0 = time.perf_counter()
                try:
                    score = tool.verify(ctx, ins, node.params, res.value)
                except Exception as e:  # noqa: BLE001
                    verr = f"{e.__class__.__name__}: {e}"
                vlat = (time.perf_counter() - v0) * 1000   # checking costs time too; it is part of the node's latency
                self.tracker.record(CallResult(output="", slot=f"{node.tool}:verify", model="verifier", latency_ms=vlat,
                                               tokens_in=0, tokens_out=0, cost_proxy=0.0,
                                               meta={"node": node.id, "variant": variant}))
                rec.latency_ms += vlat
            rounds = res.meta.get("rounds_log")                # a tool that retries inside itself (edit_image) reports each round as an attempt
            if rounds:
                rec.attempts.extend({k: r.get(k) for k in ("variant", "score", "latency_ms", "check", "instruction", "critic", "fix")} for r in rounds)
            else:
                rec.attempts.append({"variant": variant, "score": score, "latency_ms": round(lat, 1),
                                     **({"verifier_error": verr} if verr else {})})
            if best is None or (score if score is not None else 1.0) > best[0]:
                best = (score if score is not None else 1.0, res.value, variant)
                rec.variant, rec.score = variant, score
            if verr:                           # cannot confirm the output: keep it, flag it, do not retry blindly
                stop = "verifier_error"
                break
            if score is None or score >= spec.threshold:
                stop = "confidence_passed" if score is not None else "no_verifier"
                break
            stop = "top_of_ladder" if i == len(spec.ladder) - 1 else "max_escalations"
        if best is None:
            rec.status, rec.error = "failed", last_err or "no result"
            rec.stop_reason = stop or "error"
            return None
        rec.stop_reason = stop or "top_of_ladder"
        rec.status = "passed" if stop in ("confidence_passed", "no_verifier") else "low_confidence"
        best[1].meta.setdefault("origin", node.tool)          # which tool made this value: merges and answers label their material with it
        if spec.untrusted and best[1].text:
            rec.flags = [{"kind": f.kind, "snippet": f.snippet} for f in scan(best[1].text)]
        return best[1]