"""The fixed pipeline NeuroRoute is measured against: every stage on every input, then one large-model answer.

    uploaded files -> [every perception stage that applies to each file's type] -> one answer from the large language model

No planner, no choice of tools, no confidence-driven retries: an image always gets the vision model AND the text reader, audio
and video always get the speech model, documents are always extracted, and the large model always writes the answer (with no
files at all, it simply answers the question). This is the "Input -> Model -> Output" shape with all the models switched on.

It uses the same tools, the same safe ingest, the same prompts and the same untrusted-text fencing as the routed system, so the
only differences are the ones being measured: which stages run, which model answers, and whether a failed check triggers a retry.
It cannot produce speech, sound changes or pictures, because it has no stage that does (those tasks are reported separately).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from ..clients.tracker import Tracker
from .graph import Node, Plan, check
from .ingest import ingest
from .registry import ToolSpec
from .runner import GraphRunner, JobResult, Tool, ToolContext, ToolResult, Value
from .tools import file_values
from .tools.text import GROUNDED, _from_call, labels_for, pack_context

SUMMARISE = "Summarise all of the material concisely."


def fixed_plan(request: str, files, available: set[str], ask_vision: bool = True) -> Plan:
    """Every stage that applies to each file, in file order, then one answer over everything they produced.
    ask_vision: the typed question is also put to the vision model (True), or the vision model only describes what it sees (False, a more cautious baseline)."""
    nodes: list[Node] = []
    outs: list[str] = []

    def add(tool: str, inputs: list[str], **params) -> str:
        nid = f"n{len(nodes) + 1}"
        nodes.append(Node(nid, tool, inputs, params))
        return nid

    ask = {"question": request.strip()} if request.strip() and ask_vision else {}
    for f in files:
        ref = f"file:{f.id}"
        if f.kind == "image":
            for tool in ("describe_image", "ocr_image"):
                if tool in available:
                    outs.append(add(tool, [ref], **(ask if tool == "describe_image" else {})))
        elif f.kind == "audio" and "transcribe" in available:
            outs.append(add("transcribe", [ref]))
        elif f.kind == "video":
            if {"extract_audio", "transcribe"} <= available and f.meta.get("has_audio") is not False:
                outs.append(add("transcribe", [add("extract_audio", [ref])]))
            if "video_contact_sheet" in available:
                sheet = add("video_contact_sheet", [ref])
                for tool in ("describe_image", "ocr_image"):
                    if tool in available:
                        outs.append(add(tool, [sheet], **(ask if tool == "describe_image" else {})))
        elif f.kind in ("document", "text") and "extract_document" in available:
            outs.append(add("extract_document", [ref]))
    final = add("answer_text", outs, question=request.strip() or SUMMARISE)
    return Plan(nodes, [final], None, "fixed")


def make_fixed_answer(spec: ToolSpec, client, context_chars: int = 7000, slot: str = "large") -> Tool:
    """The large model answers from everything the stages produced (or from nothing, when there were no files). Never the text router."""
    def run(ctx: ToolContext, ins: list[Value], params: dict, variant: str) -> ToolResult:
        packed, cut = pack_context([v.text or "" for v in ins], context_chars, labels_for(ins))
        q = params["question"]
        if packed:
            c = client.generate(slot, f"Material:\n{packed}\n\nQuestion: {q}", system=GROUNDED)
        else:
            c = client.generate(slot, q)
        return _from_call(c, {"context_cut": cut, "slot": slot})
    return Tool(spec, run)


@dataclass
class FixedOutcome:
    ingest: object
    plan: Plan | None = None
    errors: list[str] = field(default_factory=list)
    job: JobResult | None = None

    @property
    def ok(self) -> bool:
        return self.job is not None and self.job.ok

    @property
    def text(self) -> str:
        return " ".join((v.text or "") for v in (self.job.outputs if self.job else [])).strip()

    @property
    def tools_run(self) -> list[str]:
        return [n.tool for n in self.job.nodes if n.status != "skipped"] if self.job else []


def baseline_runner(system, slot: str = "large") -> GraphRunner:
    """The system's own tools, except that the answer is always the large model, and nothing is retried."""
    if system.client is None:
        raise RuntimeError("the fixed baseline needs the language-model client (build the system with with_llm=True)")
    tools = dict(system.tools)
    tools["answer_text"] = make_fixed_answer(system.registry["answer_text"], system.client, system.mm["limits"]["context_chars"], slot)
    return GraphRunner(system.registry, tools, Tracker(system.runner.tracker.trace_dir), max_escalations=0)


def run_fixed(system, request: str, uploads, workdir: str | Path, budget_ms: float | None = None, job_id: str = "fixed",
              slot: str = "large", ask_vision: bool = True) -> FixedOutcome:
    work = Path(workdir)
    request = (request or "").strip()
    ing = ingest(uploads, work / "in", system.limits)
    out = FixedOutcome(ing)
    plan = fixed_plan(request, ing.files, set(system.tools), ask_vision)
    clean, errs = check(plan, system.registry, {f.id: f.kind for f in ing.files}, max_nodes=40, budget_ms=budget_ms)
    if clean is None:
        out.plan, out.errors = plan, errs
        return out
    out.plan = clean
    out.job = baseline_runner(system, slot).run(clean, file_values(ing.files), ToolContext(work / "out"), budget_ms, job_id,
                                                log_name="multimodal_fixed.jsonl")
    return out