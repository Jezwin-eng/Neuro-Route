"""extract_audio and video_contact_sheet (ffmpeg)."""

from __future__ import annotations

import math
import shutil
import subprocess
from pathlib import Path

from ..registry import ToolSpec
from ..runner import Tool, ToolContext, ToolError, ToolResult, Value
from .common import out_path, run_cmd


def make_extract_audio(spec: ToolSpec, max_seconds: float = 600) -> Tool:
    def run(ctx: ToolContext, ins: list[Value], params: dict, variant: str) -> ToolResult:
        v = ins[0]
        if v.meta.get("has_audio") is False:
            raise ToolError("this video has no audio track")
        out = out_path(ctx, "audio", "wav")
        run_cmd(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(v.path), "-vn", "-ac", "1", "-ar", "16000",
                 "-t", str(max_seconds), str(out)], min(ctx.timeout_s, 120), "audio extraction")
        meta = {"duration": min(float(v.meta.get("duration") or 0) or max_seconds, max_seconds)}
        if float(v.meta.get("duration") or 0) > max_seconds:
            meta["note"] = f"only the first {max_seconds:.0f} s of audio were used"
        return ToolResult(Value("audio", path=out, meta=meta), model="ffmpeg", meta=meta)
    return Tool(spec, run)


def grab_frame(src: Path, at: float, dest: Path, timeout: float) -> str:
    """Write one frame at time `at` to dest. Returns "" on success, else ffmpeg's last stderr line.

    A seek past the last frame of a very short video is a NORMAL outcome, not an error: older ffmpeg exits 0 and writes
    nothing, newer ones exit non-zero ("Nothing was written into output file"). Either way the caller just tries
    another timestamp. Only a timeout or a missing ffmpeg is a real failure."""
    dest.unlink(missing_ok=True)
    try:
        p = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-ss", f"{at:.3f}", "-i", str(src), "-frames:v", "1",
                            "-vf", "scale=-2:360", str(dest)], capture_output=True, text=True, timeout=timeout,
                           stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired:
        raise ToolError(f"frame extraction timed out after {timeout:.0f} s") from None
    except FileNotFoundError:
        raise ToolError("frame extraction: 'ffmpeg' is not installed") from None
    if dest.exists() and dest.stat().st_size > 0:
        return ""
    return ((p.stderr or "").strip().splitlines() or ["no frame written"])[-1][:200]


def grid(n: int) -> tuple[int, int]:
    cols = math.ceil(math.sqrt(n))
    return cols, math.ceil(n / cols)


def make_video_contact_sheet(spec: ToolSpec) -> Tool:
    def run(ctx: ToolContext, ins: list[Value], params: dict, variant: str) -> ToolResult:
        try:
            from PIL import Image
        except ImportError:
            raise ToolError("Pillow is not installed (uv pip install pillow)") from None
        v = ins[0]
        n = int(params.get("frames", 9))
        dur = float(v.meta.get("duration") or 0)
        if dur <= 0:
            raise ToolError("could not determine the video's length")
        tmp = out_path(ctx, "frames", "d")
        tmp.mkdir(parents=True, exist_ok=True)
        frames = []
        try:
            first_used, err = False, ""
            for i in range(n):
                f = tmp / f"{i}.jpg"
                for at in (dur * (i + 0.5) / n, 0.0):          # the evenly spaced time, then the very first frame
                    if at == 0.0 and first_used:               # the first frame is used at most once
                        break
                    err = grab_frame(v.path, at, f, min(ctx.timeout_s, 60))
                    if not err:
                        first_used = first_used or at == 0.0
                        frames.append(Image.open(f).convert("RGB"))
                        break
            if not frames:
                raise ToolError("no frames could be read from the video" + (f" ({err})" if err else ""))
            cols, rows = grid(len(frames))
            w, h = frames[0].size
            sheet = Image.new("RGB", (cols * w, rows * h), (0, 0, 0))
            for i, im in enumerate(frames):
                sheet.paste(im.resize((w, h)), ((i % cols) * w, (i // cols) * h))
            out = out_path(ctx, "sheet", "jpg")
            sheet.save(out, quality=88)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        meta = {"frames": len(frames), "width": sheet.width, "height": sheet.height, "contact_sheet": True, "cols": cols, "rows": rows}
        return ToolResult(Value("image", path=out, meta=meta), model="ffmpeg", meta=meta)
    return Tool(spec, run)