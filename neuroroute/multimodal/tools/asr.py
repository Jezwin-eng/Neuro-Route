"""transcribe (faster-whisper, CPU int8) with a confidence taken from the model's own segment statistics."""

from __future__ import annotations

import math
import re
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from ..registry import ToolSpec
from ..runner import Tool, ToolContext, ToolError, ToolResult, Value


@dataclass
class AsrResult:
    text: str
    language: str = ""
    duration: float = 0.0
    segments: list[dict[str, float]] = field(default_factory=list)   # start, end, avg_logprob, no_speech_prob


class AsrEngine(Protocol):
    last_load_ms: float

    def transcribe(self, path: Path, size: str, language: str | None = None) -> AsrResult: ...


def load_audio(path: Path, max_seconds: float = 1800.0, timeout: float = 120.0):
    """16 kHz mono float32 samples decoded with ffmpeg.

    faster-whisper normally decodes with PyAV, whose newer releases changed the open() signature that faster-whisper
    still calls (a TypeError about 'metadata_errors'). Decoding here keeps one well-known dependency (ffmpeg, which the
    app needs anyway) and hands Whisper plain samples."""
    import numpy as np
    try:
        p = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-t", str(max_seconds), "-vn", "-ac", "1",
                            "-ar", "16000", "-f", "f32le", "-"], capture_output=True, timeout=timeout, stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired:
        raise ToolError(f"decoding the audio timed out after {timeout:.0f} s") from None
    except FileNotFoundError:
        raise ToolError("ffmpeg is not installed") from None
    if p.returncode != 0 or not p.stdout:
        tail = (p.stderr.decode("utf-8", "replace").strip().splitlines() or ["no audio data"])[-1][:200]
        raise ToolError(f"could not decode the audio: {tail}")
    return np.frombuffer(p.stdout, dtype="<f4").copy()


class FasterWhisperEngine:
    """Loads each model size once and keeps it. ``last_load_ms`` is the model-load part of the latest call."""

    def __init__(self, models_dir: Path | None = None, device: str = "cpu", compute_type: str = "int8",
                 max_seconds: float = 1800.0):
        self.root = str(Path(models_dir) / "whisper") if models_dir else None
        self.device, self.compute_type, self.max_seconds = device, compute_type, max_seconds
        self._models: dict[str, Any] = {}
        self.last_load_ms = 0.0

    def _model(self, size: str):
        if size not in self._models:
            try:
                from faster_whisper import WhisperModel
            except ImportError:
                raise ToolError("faster-whisper is not installed (uv pip install faster-whisper)") from None
            t = time.perf_counter()
            kw = {"device": self.device, "compute_type": self.compute_type, "download_root": self.root}
            try:
                try:                                       # already downloaded: load without touching the network
                    self._models[size] = WhisperModel(size, local_files_only=True, **kw)
                except Exception:  # noqa: BLE001  not downloaded yet (or unreadable): allow a download
                    self._models[size] = WhisperModel(size, local_files_only=False, **kw)
            except Exception as e:  # noqa: BLE001  download failures, missing files, unsupported compute type
                raise ToolError(f"could not load the Whisper '{size}' model ({e.__class__.__name__}: {str(e)[:150]})") from None
            self.last_load_ms += (time.perf_counter() - t) * 1000
        return self._models[size]

    def transcribe(self, path: Path, size: str, language: str | None = None) -> AsrResult:
        self.last_load_ms = 0.0
        model = self._model(size)
        audio = load_audio(path, self.max_seconds)
        try:
            segs, info = model.transcribe(audio, language=language, beam_size=5, vad_filter=True)
            rows = [{"start": s.start, "end": s.end, "avg_logprob": s.avg_logprob, "no_speech_prob": s.no_speech_prob,
                     "text": s.text} for s in segs]
        except Exception as e:  # noqa: BLE001  undecodable audio etc.
            raise ToolError(f"transcription failed ({e.__class__.__name__}: {str(e)[:150]})") from None
        text = " ".join(r["text"].strip() for r in rows).strip()
        return AsrResult(text, getattr(info, "language", "") or "", float(getattr(info, "duration", 0.0) or 0.0), rows)


def asr_confidence(segments: list[dict[str, float]]) -> float:
    """Duration-weighted mean of the per-token geometric-mean probability, discounted by the chance it is not speech.
    0.0 when no speech was found (silence, music): that is information, not an error."""
    tot = sum(max(s["end"] - s["start"], 0.0) for s in segments)
    if not segments or tot <= 0:
        return 0.0
    return max(0.0, min(1.0, sum(max(s["end"] - s["start"], 0.0) * math.exp(min(s["avg_logprob"], 0.0)) *
                                  (1.0 - s["no_speech_prob"]) for s in segments) / tot))


_WORD = re.compile(r"[a-z0-9']+")


def words(text: str) -> list[str]:
    return _WORD.findall(text.lower().replace("’", "'"))


def wer(reference: str, hypothesis: str) -> float:
    """Word error rate (edit distance over words / reference length), after lower-casing and dropping punctuation."""
    r, h = words(reference), words(hypothesis)
    if not r:
        return 0.0 if not h else 1.0
    prev = list(range(len(h) + 1))
    for i, rw in enumerate(r, 1):
        cur = [i] + [0] * len(h)
        for j, hw in enumerate(h, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (rw != hw))
        prev = cur
    return prev[-1] / len(r)


def make_transcribe(spec: ToolSpec, engine: AsrEngine, sizes: dict[str, str], max_seconds: float = 600) -> Tool:
    def run(ctx: ToolContext, ins: list[Value], params: dict, variant: str) -> ToolResult:
        v = ins[0]
        if v.path is None:
            raise ToolError("no audio file to transcribe")
        res = engine.transcribe(v.path, sizes.get(variant, variant), params.get("language"))
        conf = asr_confidence(res.segments)
        meta = {"confidence": conf, "language": res.language, "duration": res.duration, "asr_model": sizes.get(variant, variant)}
        if res.duration > max_seconds:
            meta["note"] = f"audio is {res.duration:.0f} s long; it was transcribed in full but the app expects clips under {max_seconds:.0f} s"
        load = engine.last_load_ms
        return ToolResult(Value("text", text=res.text, meta=meta), model=f"whisper-{meta['asr_model']}", load_ms=load,
                          cold=load > 250, meta={k: v for k, v in meta.items() if k != "note"})
    return Tool(spec, run, verify=lambda ctx, ins, params, out: float(out.meta.get("confidence", 0.0)))