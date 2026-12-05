"""answer_text and combine: language-model tools. Without context, answer_text is the existing text router."""

from __future__ import annotations

from typing import Any

from ...clients.types import CallResult
from ..guard import UNTRUSTED_NOTICE, fence
from ..registry import ToolSpec
from ..runner import Tool, ToolContext, ToolResult, Value

GROUNDED = ("Answer using only the material below. If it does not contain the answer, say so plainly. "
            "Be concise and accurate. " + UNTRUSTED_NOTICE)
MERGE = ("You merge several pieces of information into one coherent text. Do not invent anything that is not in them. "
         "Each piece says where it came from (speech heard, picture seen, document text): use every piece, and if a piece is a transcript of speech, "
         "include what was said. " + UNTRUSTED_NOTICE)

# What each piece IS, so a merge or an answer can tell speech from pictures from documents (the runner stamps meta['origin'] with the tool).
ORIGIN_LABELS = {"transcribe": "what was said (speech transcript)", "describe_image": "what was seen (picture description)",
                 "ocr_image": "text written in the image", "extract_document": "document text"}


def labels_for(values: list[Value]) -> list[str]:
    return [ORIGIN_LABELS.get(str(v.meta.get("origin", "")), "") for v in values if v.text and v.text.strip()]


def pack_context(texts: list[str], limit: int, labels: list[str] | None = None) -> tuple[str, bool]:
    """Numbered sections sharing the character budget evenly; the second value says whether anything was cut.
    labels (one per non-empty text, in order) say what each section is, e.g. '[2] (what was said)'."""
    keep = [i for i, t in enumerate(texts) if t and t.strip()]
    texts = [texts[i] for i in keep]
    if not texts:
        return "", False
    each = max(limit // len(texts), 200)
    cut = any(len(t) > each for t in texts)
    lab = labels if labels is not None and len(labels) == len(texts) else [""] * len(texts)
    return "\n\n".join(fence(f"[{i}]" + (f" ({lab[i - 1]})" if lab[i - 1] else ""), t[:each]) for i, t in enumerate(texts, 1)), cut


def _from_call(c: CallResult, meta: dict[str, Any]) -> ToolResult:
    return ToolResult(Value("text", text=c.output.strip(), meta=meta), latency_ms=c.latency_ms, model=c.model,
                      tokens_in=c.tokens_in, tokens_out=c.tokens_out, cost_proxy=c.cost_proxy, load_ms=c.load_ms,
                      cold=c.cold, cached=c.cached, meta=meta)


def make_answer_text(spec: ToolSpec, client, router, context_chars: int = 7000, slot: str = "medium") -> Tool:
    def run(ctx: ToolContext, ins: list[Value], params: dict, variant: str) -> ToolResult:
        q = params["question"]
        ctx_texts = [v.text or "" for v in ins]
        if not any(t.strip() for t in ctx_texts):
            # No supplied material (or it was empty): the question goes to the text router unchanged.
            res = router.answer(q, qid="mm", log_name="mm_router.jsonl")
            meta = {"bucket": res.gate.bucket, "confidence": res.exec.confidence, "escalations": res.exec.escalations,
                    "stop_reason": res.exec.stop_reason, "answered_by": res.exec.answered_by}
            if ins:
                meta["note"] = "the supplied material was empty, so the question was answered without it"
            t = res.trace
            return ToolResult(Value("text", text=res.output, meta=meta), latency_ms=t.latency_ms, model=str(res.exec.answered_by),
                              tokens_in=t.tokens_in, tokens_out=t.tokens_out, cost_proxy=t.cost_proxy, load_ms=t.swap_ms,
                              cold=t.swap_ms > 0, cached=all(n.cached for n in t.nodes) if t.nodes else False, meta=meta)
        packed, cut = pack_context(ctx_texts, context_chars, labels_for(ins))
        c = client.generate(slot, f"Material:\n{packed}\n\nQuestion: {q}", system=GROUNDED)
        return _from_call(c, {"context_cut": cut, **({"note": "the supplied text was longer than fits; parts were cut"} if cut else {})})
    return Tool(spec, run)


def make_combine(spec: ToolSpec, client, context_chars: int = 7000, slot: str = "medium") -> Tool:
    def run(ctx: ToolContext, ins: list[Value], params: dict, variant: str) -> ToolResult:
        packed, cut = pack_context([v.text or "" for v in ins], context_chars, labels_for(ins))
        if not packed:
            return ToolResult(Value("text", text="", meta={"note": "nothing to combine"}), latency_ms=0.0, model="none")
        c = client.generate(slot, f"Pieces:\n{packed}\n\nTask: {params.get('instruction', spec.params[0].default)}", system=MERGE)
        return _from_call(c, {"context_cut": cut})
    return Tool(spec, run)