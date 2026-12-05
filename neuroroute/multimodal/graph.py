"""The plan: a small typed DAG of tool calls. Produced by a planner (rules or an LLM), checked here, run by the runner.

JSON form (what an LLM planner emits):
  {"nodes": [{"id": "n1", "tool": "describe_image", "inputs": ["file:f1"], "params": {"question": "..."}}, ...],
   "outputs": ["n1"], "budget_ms": 90000}
An input is "file:<id>" for an uploaded file or the id of an earlier node.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from .registry import Registry

_ID = re.compile(r"^[A-Za-z][A-Za-z0-9_]{0,31}$")


class PlanError(ValueError):
    """The plan is not even structurally a plan."""


@dataclass
class Node:
    id: str
    tool: str
    inputs: list[str] = field(default_factory=list)
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class Plan:
    nodes: list[Node]
    outputs: list[str]
    budget_ms: float | None = None
    source: str = "rules"                 # rules | llm
    notes: list[str] = field(default_factory=list)
    caveats: list[str] = field(default_factory=list)   # things asked for that the system cannot do; shown up front, never hidden

    def node(self, nid: str) -> Node:
        return next(n for n in self.nodes if n.id == nid)


def file_ref(file_id: str) -> str:
    return f"file:{file_id}"


def plan_from_dict(d: Any, source: str = "llm") -> Plan:
    """Structure only. Everything semantic is checked by ``check``."""
    if not isinstance(d, dict) or not isinstance(d.get("nodes"), list) or not d["nodes"]:
        raise PlanError("a plan needs a non-empty 'nodes' list")
    nodes = []
    for raw in d["nodes"]:
        if not isinstance(raw, dict) or not isinstance(raw.get("id"), str) or not isinstance(raw.get("tool"), str):
            raise PlanError("every node needs string 'id' and 'tool'")
        ins, params = raw.get("inputs", []), raw.get("params", {})
        if not isinstance(ins, list) or not all(isinstance(i, str) for i in ins) or not isinstance(params, dict):
            raise PlanError(f"node {raw['id']}: 'inputs' must be a list of strings and 'params' an object")
        nodes.append(Node(raw["id"], raw["tool"], list(ins), dict(params)))
    outs = d.get("outputs", d.get("output"))
    if isinstance(outs, str):
        outs = [outs]
    if not isinstance(outs, list) or not outs or not all(isinstance(o, str) for o in outs):
        raise PlanError("a plan needs 'outputs' (a list of node ids)")
    b = d.get("budget_ms")
    return Plan(nodes, list(outs), float(b) if isinstance(b, (int, float)) and not isinstance(b, bool) else None, source)


def plan_to_dict(p: Plan) -> dict[str, Any]:
    return {"nodes": [{"id": n.id, "tool": n.tool, "inputs": n.inputs, "params": n.params} for n in p.nodes],
            "outputs": p.outputs, "budget_ms": p.budget_ms}


def topo_order(plan: Plan) -> list[Node] | None:
    """Dependencies first (original order breaks ties). None if there is a cycle."""
    ids = {n.id for n in plan.nodes}
    done: set[str] = set()
    out: list[Node] = []
    pending = list(plan.nodes)
    while pending:
        ready = [n for n in pending if all(i.startswith("file:") or i not in ids or i in done for i in n.inputs)]
        if not ready:
            return None
        n = ready[0]
        out.append(n)
        done.add(n.id)
        pending.remove(n)
    return out


def estimate_ms(plan: Plan, registry: Registry) -> float:
    return sum(registry[n.tool].est_ms for n in plan.nodes if n.tool in registry)


def prune_unused(plan: Plan) -> Plan:
    """Drop nodes that do not feed any declared output (a planner may emit extras)."""
    by_id = {n.id: n for n in plan.nodes}
    keep: set[str] = set()
    stack = list(plan.outputs)
    while stack:
        i = stack.pop()
        if i in by_id and i not in keep:
            keep.add(i)
            stack.extend(x for x in by_id[i].inputs if not x.startswith("file:"))
    dropped = [n.id for n in plan.nodes if n.id not in keep]
    notes = plan.notes + ([f"dropped unused nodes: {', '.join(dropped)}"] if dropped else [])
    return Plan([n for n in plan.nodes if n.id in keep], plan.outputs, plan.budget_ms, plan.source, notes, list(plan.caveats))


def check(plan: Plan, registry: Registry, files: dict[str, str], *, max_nodes: int = 12,
          budget_ms: float | None = None, extra: dict[str, str] | None = None) -> tuple[Plan | None, list[str]]:
    """Validate and normalise. files maps uploaded file id -> kind. `extra` maps ids of values that already exist (the
    perception stage's results) to their type, so a plan may use them as inputs. Returns (clean plan, []) or (None, errors)."""
    extra = extra or {}
    errs: list[str] = []
    ids = [n.id for n in plan.nodes]
    if len(plan.nodes) > max_nodes:
        errs.append(f"too many nodes ({len(plan.nodes)} > {max_nodes})")
    if len(set(ids)) != len(ids):
        errs.append("duplicate node ids")
    for i in ids:
        if not _ID.match(i):
            errs.append(f"bad node id '{i}'")
    out_type: dict[str, str] = {}
    cleaned: dict[str, dict[str, Any]] = {}
    for n in plan.nodes:
        if n.tool not in registry:
            errs.append(f"{n.id}: unknown tool '{n.tool}'")
            continue
        out_type[n.id] = registry[n.tool].output
        cleaned[n.id], pe = registry.check_params(n.tool, n.params)
        errs += [f"{n.id}: {e}" for e in pe]
    for o in plan.outputs:
        if o not in ids:
            errs.append(f"output '{o}' is not a node")
    for n in plan.nodes:
        if n.tool not in registry:
            continue
        spec = registry[n.tool]
        k = len(n.inputs)
        hi = None if spec.variadic else len(spec.inputs)
        if k < spec.lo or (hi is not None and k > hi):
            want = f"at least {spec.lo}" if spec.variadic else (f"{spec.lo}" if spec.lo == hi else f"{spec.lo}-{hi}")
            errs.append(f"{n.id}: {n.tool} takes {want} input(s), got {k}")
        for pos, ref in enumerate(n.inputs):
            if ref.startswith("file:"):
                kind = files.get(ref[5:])
                if kind is None:
                    errs.append(f"{n.id}: no uploaded file '{ref[5:]}'")
                    continue
            elif ref in out_type:
                kind = out_type[ref]
            elif ref in extra and ref not in ids:
                kind = extra[ref]
            elif ref in ids:
                continue                       # its tool was unknown; already reported
            else:
                errs.append(f"{n.id}: input '{ref}' is neither an uploaded file nor a node")
                continue
            if kind not in spec.input_types(pos):
                errs.append(f"{n.id}: input {pos + 1} of {n.tool} must be {'/'.join(spec.input_types(pos))}, got {kind} ({ref})")
    if not errs and topo_order(plan) is None:
        errs.append("the plan has a cycle")
    budget = budget_ms if budget_ms is not None else plan.budget_ms
    if not errs and budget is not None and estimate_ms(plan, registry) > budget:
        errs.append(f"estimated {estimate_ms(plan, registry):.0f} ms exceeds the budget of {budget:.0f} ms")
    if errs:
        return None, errs
    pruned = prune_unused(plan)
    final = Plan([Node(n.id, n.tool, list(n.inputs), cleaned[n.id]) for n in pruned.nodes], list(plan.outputs),
                 budget, plan.source, pruned.notes, list(pruned.caveats))
    return final, []


def schedule(plan: Plan, registry: Registry) -> list[Node]:
    """Execution order: dependencies first, and among ready nodes prefer the same scheduling group as the node just
    run, so one heavy model stays resident (6 GB: one at a time) instead of swapping back and forth."""
    ids = {n.id for n in plan.nodes}
    done: set[str] = set()
    pending = list(plan.nodes)
    out: list[Node] = []
    last = None
    while pending:
        ready = [n for n in pending if all(i.startswith("file:") or i not in ids or i in done for i in n.inputs)]
        if not ready:
            raise PlanError("the plan has a cycle")
        ready.sort(key=lambda n: (registry[n.tool].group != last, plan.nodes.index(n)))
        n = ready[0]
        out.append(n)
        done.add(n.id)
        pending.remove(n)
        last = registry[n.tool].group
    return out