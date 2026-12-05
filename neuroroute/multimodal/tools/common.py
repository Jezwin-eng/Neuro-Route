"""Helpers shared by the tool implementations."""

from __future__ import annotations

import subprocess
import uuid
from pathlib import Path

from ..runner import ToolContext, ToolError


def out_path(ctx: ToolContext, stem: str, ext: str) -> Path:
    ctx.workdir.mkdir(parents=True, exist_ok=True)
    return ctx.workdir / f"{stem}_{uuid.uuid4().hex[:8]}.{ext}"


def run_cmd(cmd: list[str], timeout: float, what: str) -> subprocess.CompletedProcess:
    """Run a helper program with a timeout. Failure is a ToolError with the tail of stderr, never a traceback."""
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired:
        raise ToolError(f"{what} timed out after {timeout:.0f} s") from None
    except FileNotFoundError:
        raise ToolError(f"{what}: '{cmd[0]}' is not installed") from None
    if p.returncode != 0:
        tail = (p.stderr or "").strip().splitlines()[-1:] or ["unknown error"]
        raise ToolError(f"{what} failed: {tail[0][:200]}")
    return p