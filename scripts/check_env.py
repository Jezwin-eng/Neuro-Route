"""One-command environment check for the multimodal app. Prints what works, what is missing, and what to run.

    python scripts/check_env.py

Standard library only, so it runs in any environment. Paste its whole output when asking for help.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import urllib.request
from importlib import metadata

# (pip name, required now?, what needs it)
PACKAGES = [
    ("pyyaml", True, "config"), ("streamlit", True, "web app"), ("matplotlib", True, "result plots"),
    ("numpy", True, "everything numeric"), ("pillow", True, "images"), ("pypdf", True, "PDF text"),
    ("python-docx", True, "DOCX text"), ("faster-whisper", True, "transcribe tool"),
    ("soundfile", True, "audio files"), ("onnxruntime", False, "kokoro TTS"), ("kokoro-onnx", False, "speak tool"),
    ("torch", False, "generate_image (and enhance / edit later)"), ("diffusers", False, "generate_image"),
    ("transformers", False, "generate_image text encoder"), ("accelerate", False, "generate_image memory offload"),
]
OLLAMA_MODELS = ["qwen3:1.7b", "qwen3:4b-instruct-2507-q4_K_M", "qwen3:8b", "all-minilm", "qwen3-vl:4b-instruct"]


def pkg_version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def run(cmd: list[str], timeout: float = 10.0) -> str | None:
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return p.stdout.strip() if p.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        return None


def main() -> int:
    todo: list[str] = []
    print(f"python      {sys.version.split()[0]}   ({sys.executable})")
    if sys.prefix == sys.base_prefix:
        print("            WARNING: not inside a virtual environment (activate the project's venv first)")

    print("\npackages")
    missing_required, missing_optional = [], []
    for name, required, why in PACKAGES:
        v = pkg_version(name)
        flag = "ok     " if v else ("MISSING" if required else "absent ")
        print(f"  {flag} {name:<16} {v or '-':<10} {why}")
        if not v:
            (missing_required if required else missing_optional).append(name)
    if missing_required:
        todo.append("uv pip install " + " ".join(missing_required))

    print("\nprograms")
    for prog, need in (("ffmpeg", True), ("ffprobe", True), ("nvidia-smi", True), ("espeak-ng", False)):
        path = shutil.which(prog)
        print(f"  {'ok     ' if path else ('MISSING' if need else 'absent ')} {prog:<11} {path or ''}")
        if not path and need:
            todo.append(f"install {prog} (Arch: sudo pacman -S {'ffmpeg' if 'ff' in prog else 'nvidia-utils'})")

    print("\ngpu / memory")
    smi = run(["nvidia-smi", "--query-gpu=name,memory.total,memory.used", "--format=csv,noheader"])
    print(f"  gpu         {smi or 'not found'}")
    free_gb = shutil.disk_usage(".").free / 2**30
    print(f"  disk free   {free_gb:.1f} GB here" + ("   <-- low: model downloads need 10-15 GB" if free_gb < 20 else ""))
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemAvailable"):
                print(f"  ram free    {int(line.split()[1]) / 2**20:.1f} GB available")
    except OSError:
        pass
    if pkg_version("torch"):
        out = run([sys.executable, "-c", "import torch;print(torch.cuda.is_available(), torch.version.cuda, "
                   "torch.cuda.get_device_name(0) if torch.cuda.is_available() else '-')"], 60)
        print(f"  torch cuda  {out or 'import failed'}")

    print("\nollama")
    try:
        with urllib.request.urlopen("http://localhost:11434/api/tags", timeout=5) as r:
            have = {m["name"] for m in json.load(r).get("models", [])}
        for m in OLLAMA_MODELS:
            ok = m in have or f"{m}:latest" in have
            print(f"  {'ok     ' if ok else 'MISSING'} {m}")
            if not ok:
                todo.append(f"ollama pull {m}")
    except Exception as e:  # noqa: BLE001
        print(f"  cannot reach Ollama at localhost:11434 ({e.__class__.__name__}); start it: sudo systemctl start ollama")

    print("\nnext")
    for t in todo or ["nothing required is missing"]:
        print(f"  {t}")
    if missing_optional:
        print(f"  (optional, later: {', '.join(missing_optional)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())