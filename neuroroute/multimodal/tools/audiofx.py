"""audio_effect: change how an audio clip sounds (pitch, pace, robot, echo...) with ffmpeg. No model, no GPU.

Pitch changes keep the speed (resample to change pitch, then a tempo filter to undo the speed change); pace changes keep
the pitch. The result is checked: it must exist, have a length, and not be silent."""

from __future__ import annotations

import wave

from ..registry import ToolSpec
from ..runner import Tool, ToolContext, ToolError, ToolResult, Value
from .common import out_path, run_cmd

SR = 24000


def _pitch(f: float) -> str:
    """Pitch x f at the original speed. atempo only accepts 0.5-2, which covers every factor used here."""
    return f"aresample={SR},asetrate={round(SR * f)},aresample={SR},atempo={1 / f:.4f}"


EFFECTS: dict[str, str] = {
    "deep": _pitch(0.8),
    "high": _pitch(1.3),
    "chipmunk": _pitch(1.7),
    "monster": _pitch(0.62) + ",aecho=0.8:0.6:45:0.3",
    "monkey": _pitch(1.5) + ",atempo=1.25",                     # an approximation: higher and quicker, not a real monkey
    "robot": "afftfilt=real='hypot(re,im)*cos(0)':imag='hypot(re,im)*sin(0)':win_size=512:overlap=0.75",
    "echo": "aecho=0.8:0.9:70|140:0.5|0.3",
    "slow": "atempo=0.75",
    "fast": "atempo=1.4",
    "telephone": "highpass=f=300,lowpass=f=3400",
}
APPROXIMATE = {"monkey": "There is no monkey voice model: this is the voice pitched up and sped up, an approximation."}


def audio_stats(path) -> tuple[float, float]:
    """(seconds, peak 0..1) of a 16-bit PCM wav."""
    import numpy as np
    with wave.open(str(path), "rb") as w:
        n, sr, ch = w.getnframes(), w.getframerate(), w.getnchannels()
        raw = w.readframes(n)
    if n == 0 or ch < 1:
        return 0.0, 0.0
    x = np.frombuffer(raw, dtype="<i2")
    return n / sr, float(np.abs(x).max()) / 32768 if len(x) else 0.0


def make_audio_effect(spec: ToolSpec) -> Tool:
    def run(ctx: ToolContext, ins: list[Value], params: dict, variant: str) -> ToolResult:
        v = ins[0]
        eff = params["effect"]
        if v.path is None:
            raise ToolError("no audio to change")
        out = out_path(ctx, f"fx_{eff}", "wav")
        run_cmd(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(v.path), "-vn", "-ac", "1", "-af", EFFECTS[eff],
                 "-ar", str(SR), "-c:a", "pcm_s16le", str(out)], min(ctx.timeout_s, 120), f"the {eff} effect")
        try:
            dur, peak = audio_stats(out)
        except (wave.Error, EOFError, OSError):
            raise ToolError(f"the {eff} effect produced a file that cannot be read") from None
        if dur < 0.05:
            raise ToolError(f"the {eff} effect produced no audio")
        if peak < 0.003:
            raise ToolError(f"the {eff} effect produced silence")
        meta = {"duration": round(dur, 2), "effect": eff}
        if eff in APPROXIMATE:
            meta["note"] = APPROXIMATE[eff]
        return ToolResult(Value("audio", path=out, meta=meta), model=f"ffmpeg:{eff}", meta=meta)
    return Tool(spec, run)