"""describe_image: ask a vision-language model (via Ollama) about an image."""

from __future__ import annotations

import base64
import io
import json
import re
import urllib.error
import urllib.request
from pathlib import Path
from typing import Protocol

from ..registry import ToolSpec
from ..runner import Tool, ToolContext, ToolError, ToolResult, Value

_THINK = re.compile(r"<think>.*?</think>\s*", re.S)


def prepare_image(path: Path, max_side: int = 1024) -> str:
    """Base64 JPEG, EXIF-rotated, RGB, shrunk so the longest side is at most max_side (bounds tokens and time)."""
    try:
        from PIL import Image, ImageOps
    except ImportError:
        raise ToolError("Pillow is not installed (uv pip install pillow)") from None
    try:
        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            im.thumbnail((max_side, max_side))
            buf = io.BytesIO()
            im.save(buf, "JPEG", quality=90)
    except Exception as e:  # noqa: BLE001
        raise ToolError(f"could not open the image ({e.__class__.__name__})") from None
    return base64.b64encode(buf.getvalue()).decode()


class VisionEngine(Protocol):
    def ask(self, path: Path, question: str) -> dict: ...


class OllamaVision:
    def __init__(self, url: str, model: str, max_side: int = 1024, num_predict: int = 400, keep_alive: str = "2m",
                 timeout_s: float = 180):
        self.url, self.model, self.max_side = url.rstrip("/"), model, max_side
        self.num_predict, self.keep_alive, self.timeout_s = num_predict, keep_alive, timeout_s

    def _post(self, body: dict) -> dict:
        req = urllib.request.Request(f"{self.url}/api/chat", json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout_s) as r:
            return json.load(r)

    @staticmethod
    def _content(r: dict) -> str:
        return _THINK.sub("", (r.get("message") or {}).get("content", "") or "").strip()

    def ask_text(self, question: str) -> dict:
        """The same model, a question with no picture (used to compare two written descriptions)."""
        return self.ask(None, question)

    def ask(self, path: Path | None, question: str) -> dict:
        msg = {"role": "user", "content": question, **({"images": [prepare_image(path, self.max_side)]} if path is not None else {})}
        body = {"model": self.model, "stream": False, "think": False, "keep_alive": self.keep_alive,
                "messages": [msg],
                "options": {"temperature": 0, "num_predict": self.num_predict, "num_ctx": 4096}}
        try:
            try:
                r = self._post(body)
            except urllib.error.HTTPError as e:
                detail = e.read().decode("utf-8", "replace")
                if e.code == 400 and "think" in detail.lower():          # this model has no thinking switch
                    body.pop("think")
                    r = self._post(body)
                elif e.code == 404:
                    raise ToolError(f"model '{self.model}' is not installed; run: ollama pull {self.model}") from None
                else:
                    raise ToolError(f"Ollama error {e.code}: {detail[:200]}") from None
            if not self._content(r):
                # An empty answer means the token budget went on something that is not the answer (hidden reasoning, say).
                # Ask once more with a larger budget; if it is still empty the caller reports what the model said.
                body["options"] = {**body["options"], "num_predict": self.num_predict * 3}
                r2 = self._post(body)
                r = r2 if self._content(r2) or r2.get("eval_count", 0) >= r.get("eval_count", 0) else r
            return r
        except urllib.error.URLError:
            raise ToolError(f"cannot reach Ollama at {self.url}; start it with: sudo systemctl start ollama") from None
        except TimeoutError:
            raise ToolError(f"the vision model did not answer within {self.timeout_s:.0f} s") from None


def make_describe_image(spec: ToolSpec, engine: VisionEngine) -> Tool:
    def run(ctx: ToolContext, ins: list[Value], params: dict, variant: str) -> ToolResult:
        v = ins[0]
        if v.path is None:
            raise ToolError("no image to look at")
        question = params.get("question") or spec.params[0].default
        if v.meta.get("contact_sheet"):                        # a tiled sheet of video frames: say so, or the model reports 'a single static image'
            n = v.meta.get("frames", "several")
            question = (f"This picture is a grid of {n} frames taken in order from ONE video (left to right, then top to bottom). "
                        f"Treat each tile as a moment in the video, not as one picture. {question}")
        r = engine.ask(v.path, question)
        text = OllamaVision._content(r)
        if not text:
            m = r.get("message") or {}
            raise ToolError(f"the vision model returned no text (done_reason={r.get('done_reason')}, "
                            f"generated {r.get('eval_count', 0)} tokens, hidden reasoning {len(m.get('thinking') or '')} chars)")
        load = float(r.get("load_duration", 0) or 0) / 1e6
        return ToolResult(Value("text", text=text), model=r.get("model", "vision"), tokens_in=int(r.get("prompt_eval_count", 0) or 0),
                          tokens_out=int(r.get("eval_count", 0) or 0), load_ms=load, cold=load > 250)
    return Tool(spec, run)


OCR_PROMPT = ("Transcribe all text that is visible in this image, exactly as written and in reading order. Output only the text, "
              "with no commentary and no description. If there is no readable text, output exactly: NONE")


def make_ocr_image(spec: ToolSpec, engine: VisionEngine) -> Tool:
    """ocr_image: the text in an image as its own step. Empty text (not an error) when the image has none."""
    def run(ctx: ToolContext, ins: list[Value], params: dict, variant: str) -> ToolResult:
        v = ins[0]
        if v.path is None:
            raise ToolError("no image to read")
        r = engine.ask(v.path, OCR_PROMPT)
        text = OllamaVision._content(r)
        if re.fullmatch(r"\W*none\W*", text, re.I):
            text = ""
        meta = {"has_text": bool(text)}
        load = float(r.get("load_duration", 0) or 0) / 1e6
        return ToolResult(Value("text", text=text, meta=meta), model=r.get("model", "vision"), tokens_in=int(r.get("prompt_eval_count", 0) or 0),
                          tokens_out=int(r.get("eval_count", 0) or 0), load_ms=load, cold=load > 250, meta=meta)
    return Tool(spec, run)