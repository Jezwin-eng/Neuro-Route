"""The whole multimodal request in one call: uploads -> safe ingest -> plan -> check -> run -> outcome.

    system = build_system()                                   # once (loads config, connects to Ollama)
    out = run_request(system, "Say hello in a girl voice", [], workdir)
    out.job.outputs                                           # the produced values (text / audio / image files)
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..clients.tracker import Tracker
from .config import ROOT, load_mm_config
from .graph import Plan, check
from .perceive import perceive
from .planner import _DELEGATE, _SPEAK_INTENT, Decision, FileInfo, OllamaPlannerLLM, Percept, Planner
from .ingest import IngestResult, Limits, ingest
from .registry import ACTING_TOOLS, Registry, default_registry
from .rules import _EDIT, _ENHANCE, _NOT_EDIT, Refusal, effects_in, file_facts, instruction_from_text, rule_plan
from .runner import GraphRunner, JobResult, Tool, ToolContext, Value
from .tools import build_tools, file_values


SETUP_HINTS = {"generate_image": "uv add torch diffusers transformers accelerate, then python scripts/fetch_models.py --image",
               "edit_image": "uv add torch diffusers transformers accelerate, then python scripts/fetch_models.py --edit",
               "enhance_image": "not implemented yet"}


@dataclass
class MMSystem:
    registry: Registry
    tools: dict[str, Tool]
    runner: GraphRunner
    mm: dict[str, Any]
    limits: Limits = field(default_factory=Limits)
    planner: Planner | None = None            # the LLM planner; None means the rule planner alone
    client: Any = None                        # the language-model client (the fixed baseline answers with it directly)


def build_system(mm: dict[str, Any] | None = None, with_llm: bool = True, use_cache: bool = False,
                 engines: dict[str, Any] | None = None, client=None, router=None, trace_dir: Path | None = None,
                 planner: "Planner | bool | None" = None) -> MMSystem:
    """with_llm connects the existing text router (needs Ollama + the models in models.yaml). Pass client/router to
    inject your own (tests do). planner: True builds the LLM planner from the config, a Planner instance is used as given,
    None/False leaves only the rule planner."""
    mm = mm or load_mm_config()
    registry = default_registry()
    if with_llm and client is None:
        from ..clients import load_config, make_client
        from ..components.retriever import Retriever
        from ..planner.plan import load_policy
        from ..router import NeuroRouter
        cfg, policy = load_config(), load_policy()
        policy.validate(set(cfg.slots))
        client = make_client(cfg, use_disk_cache=use_cache)
        router = NeuroRouter(client, Retriever.from_config(cfg, client.backend), policy, use_cache=use_cache)
    tools = build_tools(registry, mm, client, router, engines)
    # The runner keeps its OWN tracker: the text router resets the client's tracker on every call.
    runner = GraphRunner(registry, tools, Tracker(trace_dir if trace_dir is not None else ROOT / "runs"), max_escalations=1)
    if planner is True:
        pc = mm["planner"]
        planner = Planner(OllamaPlannerLLM(mm["ollama_url"], pc["model"], pc["num_ctx"], pc["num_predict"], pc["keep_alive"], pc["timeout_s"]),
                          registry, set(tools), pc["peek_chars"]) if pc.get("enabled", True) else None
    return MMSystem(registry, tools, runner, mm, planner=planner or None, client=client)


@dataclass
class Proposal:
    """An instruction found INSIDE an uploaded file while the user typed nothing. Nothing has been run: text in a file is
    data, so the user confirms it first (or turns on 'follow instructions in files')."""
    instruction: str
    source: str                        # the file it was found in


@dataclass
class Outcome:
    request: str
    ingest: IngestResult
    plan: Plan | None = None
    refusal: Refusal | None = None
    plan_errors: list[str] = field(default_factory=list)
    unavailable: list[str] = field(default_factory=list)       # tools the plan needs that are not installed
    job: JobResult | None = None
    understanding: str = ""                                    # what the planner thinks was asked, in plain words
    planned_by: str = "rules"                                  # rules | llm
    planner_note: str = ""                                     # why the rules were used instead, or how many repairs it took
    planner_ms: float = 0.0
    planner_calls: int = 0
    percepts: list[Percept] = field(default_factory=list)      # what was read inside the files before planning
    perception: JobResult | None = None
    proposal: Proposal | None = None
    flags: list[dict[str, str]] = field(default_factory=list)  # injection-looking text found in files: {file, kind, snippet}

    @property
    def ok(self) -> bool:
        return self.job is not None and self.job.ok

    @property
    def caveats(self) -> list[str]:
        """Parts of the request the system could not do (it did the rest). Always shown, never buried."""
        return list(self.plan.caveats) if self.plan is not None else []

    @property
    def message(self) -> str:
        """One plain sentence about what happened, for the UI."""
        if self.proposal:
            return (f'You typed nothing, but "{self.proposal.source}" contains an instruction: "{self.proposal.instruction}". '
                    "Nothing was run. Confirm it below to run it.")
        if self.refusal:
            if self.ingest.rejected and not self.ingest.files:        # say WHY nothing was usable
                return "None of the uploaded files could be used: " + "; ".join(
                    f"{r.name} ({r.reason})" for r in self.ingest.rejected[:3])
            return self.refusal.reason
        if self.plan_errors:
            return "The plan was not valid: " + "; ".join(self.plan_errors[:3])
        if self.unavailable:
            return "This request needs a tool that is not available yet: " + ", ".join(
                f"{t} ({SETUP_HINTS[t]})" if t in SETUP_HINTS else t for t in self.unavailable)
        if self.job is None:
            return "Nothing was run."
        if self.job.ok:
            return "Done, but not everything you asked for was possible (see below)." if self.caveats else "Done."
        failed = [n for n in self.job.nodes if n.status in ("failed", "skipped")]
        why = next((n.error or n.stop_reason for n in failed if n.status == "failed"), self.job.stop_reason)
        return f"Could not finish: {why}"


def _file_infos(files) -> list[FileInfo]:
    return [FileInfo(f.id, f.kind, f.name, dict(f.meta)) for f in files]


def _plan_with_llm(system: MMSystem, request: str, ing, work: Path, budget_ms: float | None, out: Outcome):
    """Returns (Decision, preset values). Perception runs first when nothing was typed, or when the planner asks to look."""
    infos = _file_infos(ing.files)
    preset: dict[str, Value] = {}
    percepts: list[Percept] | None = None

    def look() -> None:
        nonlocal percepts
        ps, job, vals = perceive(system, ing.files, work, 60_000 if budget_ms is None else min(60_000, budget_ms))
        percepts, preset_vals = ps, vals
        preset.update(preset_vals)
        out.percepts, out.perception = ps, job

    if ing.files and not request.strip():
        look()                                           # the files are the request: read them before deciding anything
    kw = lambda: dict(budget_ms=budget_ms, preset_types={k: v.type for k, v in preset.items()})  # noqa: E731
    dec = system.planner.decide(request, infos, percepts, **kw())
    calls, ms, repairs = dec.attempts, dec.ms, list(dec.repairs)
    if dec.action == "look_first" and percepts is None:
        look()
        dec = system.planner.decide(request, infos, percepts, **kw())
        calls, ms, repairs = calls + dec.attempts, ms + dec.ms, repairs + dec.repairs
    dec.attempts, dec.ms, dec.repairs = calls, ms, repairs
    return dec, preset


# Requests that build or change speech, sound or pictures need the language-model planner (several steps, parameters, things that cannot be done).
# Questions about a file ("what colour is the car?", "summarise this", "what do these two say?") are handled by the rule planner in microseconds:
# the first full comparison with the fixed pipeline showed the language-model planner plus its look-inside-the-files step cost 5-15 s on requests like these.
_MAKE_HINT = re.compile(r"\b(draw|paint|sketch|illustrate|generate|create|make|produce|render|design|imagine|edit|enhance|upscal\w*|sharpen|convert|translate|"
                        r"song|music|sing|speak\w*|voice\w*|aloud|narrat\w*|pronounce\w*|dub\w*|tts|text[- ]to[- ]speech)\b", re.I)


def wants_llm(request: str, has_files: bool) -> bool:
    """The gate in front of the language-model planner. Nothing typed: the files are the request, so read them with the planner.
    Typed: only when it asks for speech, a sound change, a new picture or an edit, or hands the decision to the file ("do what this says")."""
    req = (request or "").strip()
    if not req:
        return has_files
    edits = (_EDIT.search(req) or _ENHANCE.search(req)) and not _NOT_EDIT.search(req)
    return bool(_MAKE_HINT.search(req) or _SPEAK_INTENT.search(req) or effects_in(req) or edits or _DELEGATE.search(req))


def rules_cannot(request: str, files, registry, available: set[str]) -> bool:
    """True when the rule planner would refuse this typed request: that is the escalation to the language-model planner."""
    return bool(request.strip()) and isinstance(rule_plan(request, file_facts(files), registry, available), Refusal)


def _seen_text(percept_text: str) -> str:
    """The words in an image from a probe answer ('TEXT: ...\nCAPTION: ...'); other percepts (speech, documents) are used whole."""
    m = re.match(r"\s*TEXT:\s*(.*?)\s*(?:\n\s*CAPTION:.*)?$", percept_text, re.S | re.I)
    t = m.group(1) if m else percept_text
    return "" if re.fullmatch(r"\W*none\W*", t, re.I) else t


def _file_said(out: "Outcome", names: dict[str, str]) -> tuple[str, str]:
    """(file name, the words read in it) for the first file that had readable text; ('', '') if none."""
    for p in out.percepts:
        t = re.sub(r"\s+", " ", _seen_text(p.text)).strip()
        if t:
            return names.get(p.file_id, "an uploaded file"), (t[:160] + "...") if len(t) > 160 else t
    return "", ""


def _cite_file(reason: str, request: str, out: "Outcome", names: dict[str, str]) -> str:
    """When nothing was typed, say what the file asked: 'The file asks "X". I can't do X because...' Done here, not by the model, so it always holds."""
    if request.strip():
        return reason
    name, said = _file_said(out, names)
    return reason if not said or said.lower() in reason.lower() else f'"{name}" says: "{said}". {reason}'


def _probe_owner(out: Outcome, names: dict[str, str]) -> dict[str, str]:
    return {pc.node: names.get(pc.file_id, "") for pc in out.percepts}


def _collect_flags(out: Outcome, ing, jobs: list[JobResult | None], node_files: dict[str, str]) -> None:
    seen = set()
    for job in jobs:
        for rec in (job.nodes if job else []):
            for fl in rec.flags:
                key = (node_files.get(rec.id, ""), fl["kind"], fl["snippet"])
                if key not in seen:
                    seen.add(key)
                    out.flags.append({"file": key[0], **fl})


def run_request(system: MMSystem, request: str, uploads: list[tuple[str, bytes | str | Path]], workdir: str | Path,
                budget_ms: float | None = None, job_id: str = "job", planner: str = "auto",
                follow_file_instructions: bool = False) -> Outcome:
    """planner: "auto" (the language-model planner where it helps, rules as the fallback) or "rules" (rules only).
    follow_file_instructions: when nothing was typed and a file holds an instruction (an image that says "say hello"),
    False asks the user to confirm it first (the safe default); True carries it out straight away."""
    work = Path(workdir)
    request = (request or "").strip()
    original_request = request                          # what the user typed; `request` may later become an instruction found in a file
    ing = ingest(uploads, work / "in", system.limits)
    out = Outcome(request, ing)
    kinds = {f.id: f.kind for f in ing.files}
    names = {f.id: f.name for f in ing.files}
    preset: dict[str, Value] = {}
    plan: Plan | Refusal | None = None
    use_llm = system.planner is not None and planner != "rules" and (
        wants_llm(request, bool(ing.files)) or rules_cannot(request, ing.files, system.registry, set(system.tools)))
    if use_llm:
        dec, preset = _plan_with_llm(system, request, ing, work, budget_ms, out)
        out.planner_ms, out.planner_calls, out.understanding = dec.ms, dec.attempts, dec.understanding
        if dec.repairs:
            out.planner_note = f"the planner corrected itself {len(dec.repairs)} time(s)"
        src = names.get(out.percepts[0].file_id, "an uploaded file") if out.percepts else "an uploaded file"
        if dec.action == "plan":
            plan, out.planned_by = dec.plan, "llm"
            acting = any(n.tool in ACTING_TOOLS for n in plan.nodes)
            if not request and ing.files and (dec.file_instruction or acting) and acting and not follow_file_instructions:
                out.proposal, out.plan = Proposal(dec.file_instruction or _file_said(out, names)[1] or dec.understanding, src), None
                _collect_flags(out, ing, [out.perception], _probe_owner(out, names))
                return out
        elif dec.action in ("ask", "cannot"):
            out.planned_by = "llm"
            sup = [f"{n}: {system.registry[n].description}" for n in system.registry.names() if n in system.tools]
            why = dec.message or dec.understanding
            if dec.action == "cannot" and dec.file_instruction and not request:
                why = f'"{src}" asks: "{dec.file_instruction}". {why}'
            elif dec.action == "cannot":
                why = _cite_file(why, request, out, names)
            out.refusal = Refusal(why, sup)
            _collect_flags(out, ing, [out.perception], _probe_owner(out, names))
            return out
        else:                                            # fallback (or look_first that never resolved): the rules decide
            out.planner_note = "rule planner used instead: " + (dec.fallback_reason or "the planner could not decide")
    if plan is None:
        preset = {}                                      # the rules do not know about perceived values
        if not request and ing.files and not out.percepts:
            from .perceive import perceive               # rules alone still need to read the files to see an instruction in them
            out.percepts, out.perception, _ = perceive(system, ing.files, work, 60_000)
        if not request:
            for p in out.percepts:
                inst = instruction_from_text(_seen_text(p.text), system.registry)
                if inst and not follow_file_instructions:
                    out.proposal = Proposal(inst, names.get(p.file_id, "an uploaded file"))
                    _collect_flags(out, ing, [out.perception], _probe_owner(out, names))
                    return out
                if inst:
                    request = inst
                    break
        plan = rule_plan(request, file_facts(ing.files), system.registry, set(system.tools))
        if isinstance(plan, Refusal):
            out.refusal = Refusal(_cite_file(plan.reason, original_request, out, names), plan.supported)
            _collect_flags(out, ing, [out.perception], _probe_owner(out, names))
            return out
    extra = {k: v.type for k, v in preset.items()}
    clean, errs = check(plan, system.registry, kinds, budget_ms=budget_ms, extra=extra)
    if clean is None:
        out.plan, out.plan_errors = plan, errs
        _collect_flags(out, ing, [out.perception], _probe_owner(out, names))
        return out
    out.plan = clean
    out.unavailable = sorted({n.tool for n in clean.nodes if n.tool not in system.tools})
    if out.unavailable:
        return out
    out.job = system.runner.run(clean, file_values(ing.files), ToolContext(work / "out"), budget_ms, job_id, preset=preset)
    owner = {n.id: next((names[r[5:]] for r in n.inputs if r.startswith("file:") and r[5:] in names), "") for n in clean.nodes}
    _collect_flags(out, ing, [out.perception], _probe_owner(out, names))
    _collect_flags(out, ing, [out.job], owner)
    return out