"""Logic behind the multimodal web app. No Streamlit imports, so everything here is unit-tested.

It turns the pipeline's objects (Outcome, Plan, JobResult) into plain data the page just draws: the plan as a graph and
as readable steps, the produced outputs, headline numbers, and a readiness check for the local models.
"""

from __future__ import annotations

import json
import mimetypes
import shutil
import sys
import time
import urllib.request
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from neuroroute.multimodal.graph import Plan  # noqa: E402
from neuroroute.multimodal.pipeline import Outcome  # noqa: E402
from neuroroute.multimodal.registry import Registry  # noqa: E402

EXAMPLES: list[tuple[str, str]] = [
    ("Speak", 'Say "Hello world" in a girl voice'),
    ("Speak (male)", "Say good morning everyone in a deep man's voice"),
    ("Describe a file", "What is in this image? Read any text you can see."),
    ("Audio to text", "What does this audio say?"),
    ("Video", "Summarise this video"),
    ("Documents", "What are the key points of these documents?"),
    ("Draw", "Create an image of a lighthouse at night"),
    ("Plain question", "What is the capital of France?"),
]


# ---- the plan, drawn ----------------------------------------------------------------------------------------------------
def _q(s: Any) -> str:
    """Escape for a DOT double-quoted string."""
    return str(s).replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def _param_text(registry: Registry, tool: str, params: dict[str, Any]) -> str:
    spec = registry[tool]
    defaults = {p.name: p.default for p in spec.params}
    shown = []
    for k, v in params.items():
        if v is None or defaults.get(k) == v:
            continue
        t = str(v)
        shown.append(f"{k}={t[:28] + '…' if len(t) > 28 else t}")
    return ", ".join(shown)


def plan_dot(plan: Plan, file_names: dict[str, str], registry: Registry, job_status: dict[str, str] | None = None) -> str:
    """Graphviz DOT for the plan. Files are notes, tools are rounded boxes, outputs have a double border.
    job_status (node id -> status) colours the nodes after a run."""
    colours = {"passed": "#2f7d5b", "low_confidence": "#b8860b", "failed": "#b03a3a", "skipped": "#555555"}
    out = ['digraph plan {', '  rankdir=LR; bgcolor="transparent";',
           '  node [fontname="Helvetica", fontsize=11, style="rounded,filled", shape=box, fillcolor="#2b2f36", fontcolor="white", color="#6b7280"];',
           '  edge [color="#9ca3af"];']
    used = {r[5:] for n in plan.nodes for r in n.inputs if r.startswith("file:")}
    for fid in sorted(used):
        out.append(f'  "file_{_q(fid)}" [label="{_q(file_names.get(fid, fid))}", shape=note, style=filled, fillcolor="#1f2937"];')
    for n in plan.nodes:
        extra = _param_text(registry, n.tool, n.params)
        label = n.tool + (f"\\n{_q(extra)}" if extra else "")
        attrs = [f'label="{label}"']
        st = (job_status or {}).get(n.id)
        if st in colours:
            attrs.append(f'fillcolor="{colours[st]}"')
        if n.id in plan.outputs:
            attrs.append("peripheries=2")
        out.append(f'  "{_q(n.id)}" [{", ".join(attrs)}];')
    for n in plan.nodes:
        for r in n.inputs:
            src = f"file_{r[5:]}" if r.startswith("file:") else r
            out.append(f'  "{_q(src)}" -> "{_q(n.id)}";')
    out.append("}")
    return "\n".join(out)


def plan_steps(plan: Plan, registry: Registry, file_names: dict[str, str]) -> list[str]:
    """One readable line per step, in the plan's own order."""
    lines = []
    for i, n in enumerate(plan.nodes, 1):
        srcs = [file_names.get(r[5:], r[5:]) if r.startswith("file:") else f"result of {r}" for r in n.inputs]
        extra = _param_text(registry, n.tool, n.params)
        text = f"**{n.tool}** — {registry[n.tool].description}"
        if srcs:
            text += f" _(from {', '.join(srcs)})_"
        if extra:
            text += f" `{extra}`"
        lines.append(f"{i}. {text}")
    return lines


# ---- outputs --------------------------------------------------------------------------------------------------------------
@dataclass
class OutputItem:
    kind: str                       # text | audio | image | video | document
    name: str
    text: str | None = None
    path: Path | None = None
    mime: str = "application/octet-stream"
    note: str = ""


_EXT = {"audio": "wav", "image": "png", "video": "mp4", "text": "txt", "document": "bin"}


def describe_outputs(outcome: Outcome) -> list[OutputItem]:
    if outcome.job is None:
        return []
    items = []
    for i, v in enumerate(outcome.job.outputs, 1):
        if v.type == "text" or v.text is not None:
            items.append(OutputItem("text", f"answer_{i}.txt", text=v.text or ""))
            continue
        if v.path is None:
            continue
        p = Path(v.path)
        ext = p.suffix.lstrip(".") or _EXT.get(v.type, "bin")
        mime = mimetypes.guess_type(f"x.{ext}")[0] or "application/octet-stream"
        items.append(OutputItem(v.type, f"result_{i}.{ext}", path=p, mime=mime, note=str(v.meta.get("note", ""))))
    return items


def metrics(outcome: Outcome) -> dict[str, Any]:
    j = outcome.job
    ing = outcome.ingest
    m: dict[str, Any] = {"files_accepted": len(ing.files), "files_rejected": len(ing.rejected)}
    if j is not None:
        m.update(latency_s=j.latency_ms / 1000, gpu_s=j.gpu_ms / 1000, steps=len(j.nodes),
                 escalations=sum(1 for n in j.nodes if len(n.attempts) > 1),
                 low_confidence=[n.tool for n in j.nodes if n.status == "low_confidence"])
    if outcome.plan is not None:
        m["planned_by"] = outcome.plan.source
    return m


def planner_line(outcome: Outcome) -> str:
    """One sentence on who made the plan and what it cost; the reason when the rules had to step in."""
    if outcome.planned_by == "llm":
        calls = f"{outcome.planner_calls} model call{'s' if outcome.planner_calls != 1 else ''}"
        look = ", after reading the files" if outcome.percepts else ""
        note = f" ({outcome.planner_note})" if outcome.planner_note else ""
        return f"Planned by the LLM planner in {outcome.planner_ms / 1000:.1f} s{look} ({calls}){note}."
    if outcome.planner_note:
        return f"Planned by the built-in rules. {outcome.planner_note[0].upper() + outcome.planner_note[1:]}."
    return "Planned by the built-in rules."


def percept_rows(outcome: Outcome) -> list[dict[str, str]]:
    names = {f.id: f.name for f in outcome.ingest.files}
    return [{"file": names.get(p.file_id, p.file_id), "what": p.what, "text": p.text.strip()[:1500]} for p in outcome.percepts]


def status_kind(outcome: Outcome) -> str:
    """success | warning | error — what colour the headline message gets."""
    if outcome.proposal:
        return "warning"
    if outcome.ok:
        return "warning" if outcome.caveats else "success"
    if outcome.refusal or outcome.plan_errors or outcome.unavailable:
        return "warning"
    return "error"


def node_status(outcome: Outcome) -> dict[str, str]:
    return {n.id: n.status for n in outcome.job.nodes} if outcome.job else {}


# ---- files on disk --------------------------------------------------------------------------------------------------------
def new_workdir(base: Path) -> Path:
    d = Path(base) / f"{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def prune_old_jobs(base: Path, keep: int = 10) -> int:
    """Delete all but the `keep` newest job folders (each run keeps its uploads and outputs; they add up)."""
    base = Path(base)
    if not base.is_dir():
        return 0
    dirs = sorted((d for d in base.iterdir() if d.is_dir()), key=lambda d: d.stat().st_mtime, reverse=True)
    for d in dirs[keep:]:
        shutil.rmtree(d, ignore_errors=True)
    return max(0, len(dirs) - keep)


# ---- are the local models there? ------------------------------------------------------------------------------------------
@dataclass
class Check:
    name: str
    ok: bool
    fix: str = ""


def readiness(mm: dict[str, Any], timeout: float = 2.0) -> list[Check]:
    checks: list[Check] = []
    ffm = bool(shutil.which("ffmpeg"))
    checks.append(Check("ffmpeg", ffm, "" if ffm else "install ffmpeg (sudo pacman -S ffmpeg)"))
    url = str(mm.get("ollama_url", "http://localhost:11434")).rstrip("/")
    have: set[str] = set()
    up = True
    try:
        with urllib.request.urlopen(f"{url}/api/tags", timeout=timeout) as r:
            have = {m.get("name", "") for m in json.load(r).get("models", [])}
    except Exception:  # noqa: BLE001
        up = False
    checks.append(Check("Ollama", up, "" if up else "sudo systemctl start ollama"))
    pm = mm.get("planner", {})
    if up and pm.get("enabled", True) and pm.get("model"):
        ok = pm["model"] in have or f"{pm['model']}:latest" in have
        checks.append(Check(f"planner model {pm['model']}", ok, "" if ok else f"ollama pull {pm['model']}"))
    vm = mm.get("vision", {}).get("model", "")
    if up and vm:
        ok = vm in have or f"{vm}:latest" in have
        checks.append(Check(f"vision model {vm}", ok, "" if ok else f"ollama pull {vm}"))
    md = Path(mm.get("models_dir", "models"))
    tts = mm.get("tts", {})
    kok = (md / tts.get("model", "kokoro-v1.0.onnx")).exists() and (md / tts.get("voices", "voices-v1.0.bin")).exists()
    checks.append(Check("text-to-speech (Kokoro)", kok, "" if kok else "python scripts/fetch_models.py"))
    wh = (md / "whisper").is_dir() and any((md / "whisper").iterdir())
    checks.append(Check("speech-to-text (Whisper)", wh, "" if wh else "python scripts/fetch_models.py"))
    ig = mm.get("imagegen", {})
    if ig:
        from neuroroute.multimodal.tools.imagegen import libraries_present
        libs, weights = libraries_present(), (md / ig.get("folder", "sd-turbo") / "model_index.json").exists()
        fix = "" if libs and weights else ("uv add torch diffusers transformers accelerate" if not libs else "python scripts/fetch_models.py --image")
        checks.append(Check("image generation (SD-Turbo)", libs and weights, fix + ("" if libs or not fix else "  then: python scripts/fetch_models.py --image")))
    ie = mm.get("imageedit", {})
    if ie:
        from neuroroute.multimodal.tools.imagegen import libraries_present
        klein = ie.get("engine") == "klein"
        name, flag = ("image editing (FLUX.2 klein 4B)", "--edit-klein") if klein else ("image editing (InstructPix2Pix)", "--edit")
        folder = ie.get("klein", {}).get("folder", "flux2-klein-4b") if klein else ie.get("folder", "instruct-pix2pix")
        libs, weights = libraries_present(), (md / folder / "model_index.json").exists()
        pip = "uv add torch diffusers transformers accelerate" + (" bitsandbytes" if klein else "")
        fix = "" if libs and weights else (pip if not libs else f"python scripts/fetch_models.py {flag}")
        checks.append(Check(name, libs and weights, fix + ("" if libs or not fix else f"  then: python scripts/fetch_models.py {flag}")))
    return checks


def flag_lines(outcome: Outcome) -> list[str]:
    """One plain warning per injection-looking finding in the user's files."""
    out = []
    for f in outcome.flags:
        where = f'"{f["file"]}"' if f.get("file") else "a file"
        out.append(f'Text in {where} looks like it is trying to instruct the AI ({f["kind"]}: "{f["snippet"]}"). '
                   "It was treated as data and not obeyed.")
    return out