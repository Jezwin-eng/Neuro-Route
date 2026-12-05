"""Try FLUX.2 [klein] 4B on YOUR GPU before switching the app to it. It prints what you need to decide: does it start, how long, how much
GPU and system memory, and writes the edited pictures plus a before/after sheet to look at.

    python scripts/fetch_models.py --edit-klein        # once, about 16 GB
    python scripts/try_klein.py ~/Downloads/photo.jpg "put a blue top hat on his head"
    python scripts/try_klein.py photo.jpg "make it night" --runs 2 --max-side 512 --seed 7

Close other GPU programs first (the script asks Ollama to unload its models). The first run includes loading and quantising the weights
(slow, and it needs RAM: watch for swapping); the second run shows the steady edit time. If it works and you like the pictures, set
`imageedit.engine: klein` in multimodal.yaml. If it fails, nothing else changes: the app keeps using InstructPix2Pix.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from PIL import Image  # noqa: E402

from neuroroute.multimodal.config import load_mm_config  # noqa: E402
from neuroroute.multimodal.runner import ToolError  # noqa: E402
from neuroroute.multimodal.tools.imageedit import (DiffusersKleinEngine, change_amount, edit_score, prepare_image)  # noqa: E402
from neuroroute.multimodal.tools.imagegen import picture_spread, unload_ollama_models  # noqa: E402


def peak_gpu_gb() -> float | None:
    try:
        import torch
        return torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else None
    except ImportError:
        return None


def reset_peak() -> None:
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except ImportError:
        pass


def peak_ram_gb() -> float | None:
    try:
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6      # kilobytes on Linux
    except (ImportError, AttributeError):
        return None


def run_probe(engine: Any, photo: Path, instruction: str, steps: int = 4, seed: int = 7, max_side: int = 512, runs: int = 2,
              out: Path | None = None, log=print) -> list[Path]:
    """Edit the photo `runs` times with one engine; log time and memory for each; save each result and a before/after sheet."""
    multiple = getattr(engine, "MULTIPLE", 16)
    img, orig = prepare_image(photo, max_side, multiple)
    out = Path(out or ROOT / "runs" / "try_klein")
    out.mkdir(parents=True, exist_ok=True)
    before = out / "before.png"
    img.save(before)
    log(f"picture {orig[0]}x{orig[1]} -> {img.size[0]}x{img.size[1]}   instruction: {instruction!r}   steps {steps}   seed {seed}")
    saved: list[Path] = []
    for i in range(1, runs + 1):
        reset_peak()
        t = time.perf_counter()
        result = engine.edit(img, instruction, seed, steps, 1.0, 1.0)
        secs = time.perf_counter() - t
        path = out / f"edit_{i}.png"
        result.save(path)
        change, spread = change_amount(before, path), picture_spread(path)
        gpu, ram = peak_gpu_gb(), peak_ram_gb()
        score = edit_score(spread, change)
        log(f"run {i}: {secs:5.1f} s (loading {engine.last_load_ms / 1000:.1f} s)   GPU peak {'n/a' if gpu is None else f'{gpu:.2f} GB'}"
            f"   system RAM peak so far {'n/a' if ram is None else f'{ram:.1f} GB'}")
        log(f"        changed {change:.1f}/255   app check score {score:.2f}   memory mode: {getattr(engine, 'mode', '?')}")
        saved.append(path)
    sheet = Image.new("RGB", (img.width * 2, img.height))
    sheet.paste(img, (0, 0))
    sheet.paste(Image.open(saved[-1]).convert("RGB"), (img.width, 0))
    sheet.save(out / "before_after.png")
    log(f"\nlook at: {out / 'before_after.png'}  (left original, right edit)")
    return saved


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("photo", type=Path)
    ap.add_argument("instruction")
    ap.add_argument("--steps", type=int, default=None, help="default: imageedit.klein.steps (4)")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--max-side", type=int, default=None, help="default: imageedit.klein.max_side (512)")
    ap.add_argument("--runs", type=int, default=2)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--keep-ollama", action="store_true", help="do NOT unload Ollama's models first (reproduces the app when something else holds GPU memory)")
    args = ap.parse_args()
    if not args.photo.exists():
        raise SystemExit(f"no such file: {args.photo}")
    mm = load_mm_config()
    k = mm["imageedit"]["klein"]
    if args.keep_ollama:
        print("leaving Ollama's models where they are")
    else:
        print("asking Ollama to unload its models:", unload_ollama_models(mm["ollama_url"]) or "(nothing loaded, or Ollama not running)")
    engine = DiffusersKleinEngine(mm["models_dir"], k["folder"], mm["imageedit"]["offload"])
    try:
        run_probe(engine, args.photo, args.instruction, args.steps or k["steps"], args.seed, args.max_side or k["max_side"], args.runs, args.out)
    except ToolError as e:
        print(f"\nFAILED: {e}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())