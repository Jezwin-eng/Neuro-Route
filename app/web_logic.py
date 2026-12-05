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


def outputs_of(outcome: Outcome) -> list[ml.OutputItem]:
    return ml.describe_outputs(outcome)


def payload(outcome: Outcome, system: Any, job_id: str) -> tuple[dict[str, Any], list[Path]]:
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
    data: dict[str, Any] = {
        "status": ml.status_kind(out),
        "ok": bool(out.ok),
        "message": out.message,
        "understanding": out.understanding,
        "caveats": list(out.caveats),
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
    }
    return data, files