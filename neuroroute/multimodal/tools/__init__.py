"""Tool implementations and their wiring. ``build_tools`` attaches an implementation to every registry spec it can."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..registry import Registry
from ..runner import Tool, ToolError, ToolResult, Value
from .audiofx import make_audio_effect
from .asr import FasterWhisperEngine, make_transcribe
from .docs import make_extract_document
from .imageedit import DiffusersEditEngine, DiffusersKleinEngine, make_edit_image
from .imagegen import DiffusersImageEngine, libraries_present, make_generate_image, unload_ollama_models
from .media import make_extract_audio, make_video_contact_sheet
from .tts import KokoroEngine, make_speak
from .vision import OllamaVision, make_describe_image, make_ocr_image
from .text import make_answer_text, make_combine


def file_values(files, text_limit: int = 200_000) -> dict[str, Value]:
    """Ingested files -> the runner's Values. A plain-text upload is read now; everything else is passed by path."""
    out: dict[str, Value] = {}
    for f in files:
        meta = {**f.meta, "mime": f.mime, "name": f.name}
        if f.kind == "text":
            raw = Path(f.path).read_bytes()[: text_limit * 4].decode("utf-8", "replace")
            out[f.id] = Value("text", text=raw[:text_limit], path=Path(f.path), meta=meta)
        else:
            out[f.id] = Value(f.kind, path=Path(f.path), meta=meta)
    return out


def _literal(spec):
    return Tool(spec, lambda ctx, ins, params, variant: ToolResult(Value("text", text=params["text"]), latency_ms=0.0, model="literal"))


def build_tools(registry: Registry, mm: dict[str, Any], client=None, router=None, engines: dict[str, Any] | None = None) -> dict[str, Tool]:
    """engines may override 'asr', 'tts', 'vision', 'imagegen', 'imageedit' (tests do; the app uses the real ones). Tools whose dependencies
    are absent (no client/router) are simply not installed; the runner reports that as a failed node."""
    eng = dict(engines or {})
    lim = mm["limits"]
    asr = eng.get("asr") or FasterWhisperEngine(mm["models_dir"], mm["asr"]["device"], mm["asr"]["compute_type"])
    tts = eng.get("tts") or KokoroEngine(mm["models_dir"], mm["tts"]["model"], mm["tts"]["voices"])
    vis = eng.get("vision") or OllamaVision(mm["ollama_url"], mm["vision"]["model"], mm["vision"]["max_side"],
                                           mm["vision"]["num_predict"], mm["vision"]["keep_alive"], mm["vision"]["timeout_s"])
    t = {
        "literal_text": _literal(registry["literal_text"]),
        "extract_document": make_extract_document(registry["extract_document"], lim["doc_pages"]),
        "extract_audio": make_extract_audio(registry["extract_audio"], lim["max_audio_seconds"]),
        "video_contact_sheet": make_video_contact_sheet(registry["video_contact_sheet"]),
        "transcribe": make_transcribe(registry["transcribe"], asr, mm["asr"]["sizes"], lim["max_audio_seconds"]),
        "speak": make_speak(registry["speak"], tts, asr, mm["asr"]["verify_size"], mm["tts"]["max_chars"], mm["tts"]["chunk_chars"]),
        "audio_effect": make_audio_effect(registry["audio_effect"]),
        "describe_image": make_describe_image(registry["describe_image"], vis),
        "ocr_image": make_ocr_image(registry["ocr_image"], vis),
    }
    img = eng.get("imagegen")
    if img is None and libraries_present():              # without torch + diffusers the tool is simply not installed (the planner is told so)
        ig = mm["imagegen"]
        img = DiffusersImageEngine(mm["models_dir"], ig["folder"], ig["offload"])
    if img is not None:
        ig = mm["imagegen"]
        url = mm["ollama_url"]
        t["generate_image"] = make_generate_image(registry["generate_image"], img, ig["steps"], ig["size"],
                                                  before=(lambda: unload_ollama_models(url)) if ig.get("free_gpu", True) and eng.get("imagegen") is None else None)
    edit = eng.get("imageedit")
    ie = mm["imageedit"]
    klein = ie.get("engine") == "klein"
    active = ie["klein"] if klein else ie                      # the settings of the engine in use: folder, steps, max_side
    if edit is None and libraries_present():
        edit = (DiffusersKleinEngine if klein else DiffusersEditEngine)(mm["models_dir"], active["folder"], ie["offload"])
    critic = vis                                               # the model that checks edits: the picture-reading model, unless imageedit.critic_model names another
    if ie.get("critic_model") and eng.get("vision") is None:
        v = mm["vision"]
        critic = OllamaVision(mm["ollama_url"], str(ie["critic_model"]), v["max_side"], v["num_predict"], v["keep_alive"], v["timeout_s"])
    if edit is not None:
        url = mm["ollama_url"]
        t["edit_image"] = make_edit_image(registry["edit_image"], edit, active["steps"], active["max_side"],
                                          before=(lambda: unload_ollama_models(url)) if ie.get("free_gpu", True) and eng.get("imageedit") is None else None,
                                          judge=critic if ie.get("verify_with_vision", True) else None,
                                          max_rounds=int(ie.get("max_rounds", 3)))
    if client is not None:
        t["combine"] = make_combine(registry["combine"], client, lim["context_chars"])
        if router is not None:
            t["answer_text"] = make_answer_text(registry["answer_text"], client, router, lim["context_chars"])
    return t