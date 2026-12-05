"""speak: text to speech with Kokoro (ONNX, CPU), plus a verifier that listens to the result with Whisper."""

from __future__ import annotations

import re
import time
import wave
from pathlib import Path
from typing import Any, Protocol

from ..registry import ToolSpec
from ..runner import Tool, ToolContext, ToolError, ToolResult, Value
from .asr import AsrEngine, wer
from .common import out_path

VOICE_PREFS = {"female": ["af_heart", "af_bella", "af_sarah", "af_nicole", "af_sky"],
               "male": ["am_michael", "am_adam", "am_eric", "am_liam", "am_onyx"]}


class TtsEngine(Protocol):
    last_load_ms: float

    def voices(self) -> list[str]: ...

    def synthesize(self, text: str, voice: str, speed: float) -> tuple[Any, int]: ...


class KokoroEngine:
    def __init__(self, models_dir: Path, model: str = "kokoro-v1.0.onnx", voices: str = "voices-v1.0.bin"):
        self.model_path, self.voices_path = Path(models_dir) / model, Path(models_dir) / voices
        self._k = None
        self.last_load_ms = 0.0

    def _kokoro(self):
        if self._k is None:
            for p in (self.model_path, self.voices_path):
                if not p.exists():
                    raise ToolError(f"missing {p.name}; run: python scripts/fetch_models.py")
            try:
                from kokoro_onnx import Kokoro
            except ImportError:
                raise ToolError("kokoro-onnx is not installed (uv pip install kokoro-onnx)") from None
            t = time.perf_counter()
            try:
                self._k = Kokoro(str(self.model_path), str(self.voices_path))
            except Exception as e:  # noqa: BLE001
                raise ToolError(f"could not start Kokoro ({e.__class__.__name__}: {str(e)[:150]})") from None
            self.last_load_ms += (time.perf_counter() - t) * 1000
        return self._k

    def voices(self) -> list[str]:
        return sorted(self._kokoro().get_voices())

    def synthesize(self, text: str, voice: str, speed: float):
        self.last_load_ms = 0.0
        k = self._kokoro()
        try:
            return k.create(text, voice=voice, speed=speed, lang="en-us")
        except Exception as e:  # noqa: BLE001
            raise ToolError(f"speech synthesis failed ({e.__class__.__name__}: {str(e)[:150]})") from None


def write_wav(path: Path, samples, sample_rate: int) -> None:
    """16-bit mono PCM using only the standard library."""
    import numpy as np
    pcm = (np.clip(np.asarray(samples, dtype="float32"), -1.0, 1.0) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(int(sample_rate))
        w.writeframes(pcm.tobytes())


def pick_voice(available: list[str], gender: str, variant: str) -> str:
    """The preferred voices that are actually installed; the 'alternate' variant takes the next one."""
    have = [v for v in VOICE_PREFS[gender] if v in available]
    if not have:                                               # unexpected voice pack: fall back on the name prefix
        have = [v for v in available if v.startswith("af_" if gender == "female" else "am_")]
    if not have:
        raise ToolError(f"no {gender} voice is installed")
    return have[1] if variant == "alternate" and len(have) > 1 else have[0]


def chunk_text(text: str, limit: int = 280) -> list[str]:
    """Sentence-sized pieces (the synthesiser has a maximum input length)."""
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]
    out: list[str] = []
    for s in sents:
        while len(s) > limit:
            cut = s.rfind(" ", 0, limit)
            cut = cut if cut > 40 else limit
            out.append(s[:cut].strip())
            s = s[cut:].strip()
        if s:
            out.append(s)
    cur, merged = "", []
    for s in out:                                              # merge short neighbours so we do not make many tiny calls
        if cur and len(cur) + len(s) + 1 <= limit:
            cur += " " + s
        else:
            if cur:
                merged.append(cur)
            cur = s
    return merged + ([cur] if cur else [])


def make_speak(spec: ToolSpec, engine: TtsEngine, asr: AsrEngine, verify_size: str = "base.en",
               max_chars: int = 1200, chunk_chars: int = 280) -> Tool:
    def run(ctx: ToolContext, ins: list[Value], params: dict, variant: str) -> ToolResult:
        import numpy as np
        text = (ins[0].text or "").strip()
        if not text:
            raise ToolError("there is no text to speak")
        meta: dict[str, Any] = {}
        if len(text) > max_chars:
            text, meta["note"] = text[:max_chars], f"only the first {max_chars} characters were spoken"
        voice = pick_voice(engine.voices(), params.get("voice", "female"), variant)
        parts, sr = [], 24000
        for piece in chunk_text(text, chunk_chars):
            samples, sr = engine.synthesize(piece, voice, float(params.get("speed", 1.0)))
            parts += [np.asarray(samples, dtype="float32"), np.zeros(int(sr * 0.2), dtype="float32")]
        audio = np.concatenate(parts[:-1]) if parts else np.zeros(1, dtype="float32")
        out = out_path(ctx, "speech", "wav")
        write_wav(out, audio, sr)
        meta.update(voice=voice, duration=len(audio) / sr, spoken_text=text)
        load = engine.last_load_ms
        return ToolResult(Value("audio", path=out, meta=meta), model=f"kokoro:{voice}", load_ms=load, cold=load > 250,
                          meta={"voice": voice, "duration": round(meta["duration"], 2)})

    def verify(ctx: ToolContext, ins: list[Value], params: dict, out: Value) -> float:
        heard = asr.transcribe(out.path, verify_size, "en")
        out.meta["heard"] = heard.text
        out.meta["wer"] = wer(out.meta.get("spoken_text", ins[0].text or ""), heard.text)
        return max(0.0, 1.0 - out.meta["wer"])
    return Tool(spec, run, verify)