"""Look inside the uploaded files before planning: read the text in an image, transcribe speech, take the start of a document.

The probes are ordinary tools run through the ordinary runner (so they are traced, timed and bounded like everything else), and
their results are kept: the plan that follows may use them as inputs (p1, p2...) instead of doing the same work twice."""

from __future__ import annotations

from pathlib import Path

from .graph import Node, Plan, check
from .planner import Percept
from .runner import JobResult, ToolContext, Value

PROBE_IMAGE = ("Look at this image. Line 1: 'TEXT: ' then every piece of text visible in the image, exactly as written "
               "(or NONE if there is no text). Line 2: 'CAPTION: ' then one sentence saying what the image shows.")
MAX_PROBED = 6


def probe_plan(files, available: set[str]) -> tuple[Plan | None, list[tuple[str, str, str]]]:
    """(plan, [(node id, file id, what)]) — one cheap probe per file kind, at most MAX_PROBED files."""
    nodes: list[Node] = []
    what: list[tuple[str, str, str]] = []

    def add(tool: str, inputs: list[str], **params) -> str:
        nid = f"p{len(nodes) + 1}"
        nodes.append(Node(nid, tool, inputs, params))
        return nid

    for f in list(files)[:MAX_PROBED]:
        ref = f"file:{f.id}"
        if f.kind == "image" and "describe_image" in available:
            what.append((add("describe_image", [ref], question=PROBE_IMAGE), f.id, "text seen in the image, then a caption"))
        elif f.kind == "audio" and "transcribe" in available:
            what.append((add("transcribe", [ref]), f.id, "speech transcript"))
        elif f.kind == "video" and {"extract_audio", "transcribe"} <= available and f.meta.get("has_audio") is not False:
            a = add("extract_audio", [ref])
            what.append((add("transcribe", [a]), f.id, "speech transcript of the audio track"))
        elif f.kind in ("document", "text") and "extract_document" in available:
            what.append((add("extract_document", [ref], max_chars=2000), f.id, "start of the document"))
    if not nodes:
        return None, []
    return Plan(nodes, [n for n, _, _ in what], None, "probe"), what


def perceive(system, files, workdir: Path, budget_ms: float | None = 60_000) -> tuple[list[Percept], JobResult | None, dict[str, Value]]:
    """Run the probes. Returns (percepts for the prompt, the job record, every produced value by node id)."""
    from .tools import file_values
    plan, what = probe_plan(files, set(system.tools))
    if plan is None:
        return [], None, {}
    kinds = {f.id: f.kind for f in files}
    clean, errs = check(plan, system.registry, kinds)
    if clean is None:                                    # cannot happen with the fixed probes; never take the job down
        return [], None, {}
    job = system.runner.run(clean, file_values(files), ToolContext(Path(workdir) / "perceive"), budget_ms, "perceive",
                            log_name="multimodal_perceive.jsonl")
    percepts = []
    for nid, fid, w in what:
        v = job.values.get(nid)
        if v is not None and v.text is not None:
            percepts.append(Percept(nid, fid, w, v.text))
    return percepts, job, job.values