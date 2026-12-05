"""Logic behind the pixel web app (app/server.py). No HTTP in here, so it is unit-tested directly.

It turns the pipeline's Outcome into one plain JSON-able dict that the page draws, and sanitises uploaded file names.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import mm_logic as ml
from neuroroute.multimodal.pipeline import Outcome

_BAD = re.compile(r"[^\w.\- ()\[\]+,&']", re.UNICODE)


def safe_name(name: str, limit: int = 120) -> str:
    """A browser-sent file name made safe to use as a file name: no folders, no control or odd characters, never empty, never hidden."""
    base = str(name or "").replace("\\", "/").rsplit("/", 1)[-1]
    base = _BAD.sub("_", base).strip(" .") or "file"
    if len(base) > limit:
        stem, dot, ext = base.rpartition(".")
        base = (stem[: limit - len(ext) - 1] + "." + ext) if dot and len(ext) < 12 else base[:limit]
    return base


GENERATIVE = {"speak", "audio_effect", "generate_image", "edit_image"}      # the fixed pipeline has no stage that makes these


def graph_of(plan: Any, job: Any, names: dict[str, str]) -> dict[str, Any]:
    """The plan as nodes and edges for the page to draw. File inputs are nodes too. After a run each tool node carries its status,
    time, score and the number of attempts (more than one = it escalated)."""
    if plan is None:
        return {"nodes": [], "edges": []}
    recs = {n.id: n for n in job.nodes} if job is not None else {}
    nodes: list[dict[str, Any]] = []
    edges: list[list[str]] = []
    seen: set[str] = set()
    for n in plan.nodes:
        for r in n.inputs:
            if r.startswith("file:") and r not in seen:
                seen.add(r)
                nodes.append({"id": r, "kind": "file", "label": names.get(r[5:], r[5:])})
    for n in plan.nodes:
        rec = recs.get(n.id)
        nodes.append({"id": n.id, "kind": "tool", "label": n.tool, "status": rec.status if rec else "",
                      "ms": round(rec.latency_ms) if rec else None,
                      "score": round(rec.score, 2) if rec is not None and rec.score is not None else None,
                      "tries": len(rec.attempts) if rec else 0, "out": n.id in plan.outputs})
        edges += [[r, n.id] for r in n.inputs]
    return {"nodes": nodes, "edges": edges}


def edit_rounds(job: Any) -> list[dict[str, Any]]:
    """Each round of each picture edit: what the editor was told, what the checking model said, the fix hint it gave, the time and score."""
    out: list[dict[str, Any]] = []
    if job is None:
        return out
    for n in job.nodes:
        if n.tool != "edit_image":
            continue
        v = job.values.get(n.id)
        for i, r in enumerate((v.meta.get("rounds") if v is not None else None) or [], 1):
            out.append({"node": n.id, "n": i, "check": str(r.get("check", "")), "score": r.get("score"), "ms": r.get("latency_ms"),
                        "instruction": str(r.get("instruction", ""))[:300], "critic": str(r.get("critic", ""))[:1500], "fix": str(r.get("fix", ""))[:200]})
    return out


def edit_caveats(job: Any) -> list[str]:
    """One neutral line for a picture edit: it is checked and the check can be wrong. (The retries are told in DETAILS; a warning on the picture
    itself appears only when the check could not confirm the result.)"""
    if job is None or not any(n.tool == "edit_image" for n in job.nodes):
        return []
    return ["Picture edits are checked automatically, but no check is perfect. Look at the result before you rely on it."]


def comparable(outcome: Outcome, system: Any) -> tuple[bool, str]:
    """Can the same request be run through the fixed pipeline for a live side by side? (Not when it makes speech, sound or pictures.)"""
    if outcome.plan is None or outcome.job is None:
        return False, "Nothing ran, so there is nothing to compare."
    if getattr(system, "client", None) is None:
        return False, "The fixed pipeline needs the language-model client, which is not connected."
    gen = sorted({n.tool for n in outcome.plan.nodes} & GENERATIVE)
    if gen:
        return False, f"The fixed pipeline has no stage that makes speech, sound or pictures ({', '.join(gen)}), so this cannot be compared."
    return True, ""


def fixed_payload(fo: Any, wall_s: float) -> dict[str, Any]:
    """What the page shows for the fixed pipeline run: time, GPU time, the stages it ran, its answer and its graph."""
    job = fo.job
    names = {f.id: f.name for f in fo.ingest.files}
    return {"ok": bool(fo.ok), "wall_s": round(wall_s, 2), "gpu_s": round(job.gpu_ms / 1000, 2) if job else 0.0,
            "steps": len(job.nodes) if job else 0, "tools": fo.tools_run, "answer": (fo.text or "")[:4000],
            "errors": [str(e)[:200] for e in fo.errors[:5]], "graph": graph_of(fo.plan, job, names)}


def outputs_of(outcome: Outcome) -> list[ml.OutputItem]:
    return ml.describe_outputs(outcome)


def payload(outcome: Outcome, system: Any, job_id: str, wall_s: float | None = None) -> tuple[dict[str, Any], list[Path]]:
    """(what the page needs, the output files in order). File URLs are /api/file/<job>/<index>: the page never sees a server path."""
    out = outcome
    names = {f.id: f.name for f in out.ingest.files}
    items = outputs_of(out)
    files: list[Path] = []
    outputs: list[dict[str, Any]] = []
    for it in items:
        if it.kind == "text":
            outputs.append({"kind": "text", "name": it.name, "text": it.text or ""})
            continue
        files.append(it.path)
        outputs.append({"kind": it.kind, "name": it.name, "mime": it.mime, "note": it.note,
                        "url": f"/api/file/{job_id}/{len(files) - 1}"})
    m = ml.metrics(out)
    steps = []
    if out.plan is not None:
        for i, n in enumerate(out.plan.nodes, 1):
            steps.append({"n": i, "tool": n.tool, "what": system.registry[n.tool].description,
                          "from": [names.get(r[5:], r[5:]) if r.startswith("file:") else f"step {r}" for r in n.inputs],
                          "params": ml._param_text(system.registry, n.tool, n.params)})
    notes = []
    if out.plan is not None:
        notes += list(out.plan.notes)
    if out.job is not None:
        notes += list(out.job.notes)
    notes += list(out.ingest.warnings)
    notes = list(dict.fromkeys(notes))                 # the plan and the job often carry the same sentence
    caveats = list(out.caveats)
    caveats += edit_caveats(out.job)
    data: dict[str, Any] = {
        "status": ml.status_kind(out),
        "ok": bool(out.ok),
        "message": out.message,
        "understanding": out.understanding,
        "caveats": caveats,
        "planner": ml.planner_line(out),
        "flags": ml.flag_lines(out),
        "proposal": {"source": out.proposal.source, "instruction": out.proposal.instruction} if out.proposal else None,
        "can_do": list(out.refusal.supported) if out.refusal and out.refusal.supported else [],
        "outputs": outputs,
        "metrics": {k: v for k, v in m.items() if k in ("latency_s", "gpu_s", "steps", "escalations", "low_confidence",
                                                         "files_accepted", "files_rejected", "planned_by")},
        "steps": steps,
        "step_rows": [{k: ("" if v is None else v) for k, v in r.items()} for r in (out.job.rows() if out.job else [])],
        "files": [{"name": f.name, "kind": f.kind, "size": f.size, "ok": True} for f in out.ingest.files]
                 + [{"name": r.name, "reason": r.reason, "ok": False} for r in out.ingest.rejected],
        "notes": notes,
        "seen": ml.percept_rows(out),
        "graph": graph_of(out.plan, out.job, names),
        "edit_rounds": edit_rounds(out.job),
    }
    ok, why = comparable(out, system)
    data["compare"] = {"ok": ok, "why": why}
    if wall_s is not None:
        data["metrics"]["wall_s"] = round(wall_s, 2)
    return data, files