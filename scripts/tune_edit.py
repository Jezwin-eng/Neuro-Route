"""Try image-editing settings side by side on YOUR picture, so the defaults are picked by eye, not guessed.

    python scripts/tune_edit.py photo.jpg "make the skull black"
    python scripts/tune_edit.py photo.jpg "make it night" --steps 20 --seed 7 --out /tmp/tune

It edits the picture once for every combination of two settings and writes one labelled contact sheet:
  columns = image guidance (HIGHER keeps the result closer to your original; LOWER lets the model change more)
  rows    = text guidance  (HIGHER follows the instruction harder, and can over-cook the picture)
The first tile is your original. Each tile is labelled with how much the picture changed (mean difference, 0 to 255) and the score the
app's picture check would give it; remember that score only catches blank/unchanged/destroyed results, not a wrong edit.
About 12 edits at 512 px: roughly a minute or two on the RTX 3050 after the model has loaded. Close other GPU programs first.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from PIL import Image, ImageDraw  # noqa: E402

from neuroroute.multimodal.config import load_mm_config  # noqa: E402
from neuroroute.multimodal.tools.imageedit import DiffusersEditEngine, change_amount, edit_score, prepare_image  # noqa: E402
from neuroroute.multimodal.tools.imagegen import picture_spread, unload_ollama_models  # noqa: E402

IMAGE_GUIDANCE = (1.2, 1.5, 2.0, 2.5)
TEXT_GUIDANCE = (5.0, 7.5, 10.0)
LABEL_H = 34


def label_tile(img: Image.Image, text: str) -> Image.Image:
    tile = Image.new("RGB", (img.width, img.height + LABEL_H), (20, 20, 20))
    tile.paste(img, (0, LABEL_H))
    ImageDraw.Draw(tile).text((6, 4), text, fill=(240, 240, 240))
    return tile


def build_sheet(original: Image.Image, tiles: dict[tuple[float, float], Image.Image], image_guidance=IMAGE_GUIDANCE, text_guidance=TEXT_GUIDANCE) -> Image.Image:
    """Row 0 holds the original then the column headers' worth of space; row r+1 holds text guidance r. Missing tiles stay blank."""
    w, h = original.width, original.height + LABEL_H
    cols, rows = len(image_guidance) + 1, len(text_guidance)
    sheet = Image.new("RGB", (cols * w, rows * h), (0, 0, 0))
    sheet.paste(label_tile(original, "ORIGINAL"), (0, 0))
    for r, g in enumerate(text_guidance):
        for c, ig in enumerate(image_guidance):
            if (ig, g) in tiles:
                sheet.paste(tiles[(ig, g)], ((c + 1) * w, r * h))
    return sheet


def run_grid(engine: Any, picture: Path, instruction: str, steps: int = 20, seed: int = 7, max_side: int = 512, out: Path | None = None,
             image_guidance=IMAGE_GUIDANCE, text_guidance=TEXT_GUIDANCE, log=print) -> Path:
    img, orig = prepare_image(picture, max_side)
    out = Path(out or ROOT / "runs" / "tune_edit")
    out.mkdir(parents=True, exist_ok=True)
    small = out / "_original.png"
    img.save(small)
    tiles: dict[tuple[float, float], Image.Image] = {}
    for g in text_guidance:
        for ig in image_guidance:
            t0 = time.perf_counter()
            res = engine.edit(img, instruction, seed, steps, g, ig)
            path = out / f"edit_ig{ig}_g{g}.png"
            res.save(path)
            change, spread = change_amount(small, path), picture_spread(path)
            score = edit_score(spread, change)
            log(f"  image_guidance {ig:<4} text_guidance {g:<5} {time.perf_counter() - t0:5.1f} s   changed {change:5.1f}/255   spread {spread:5.1f}   check {score:.2f}")
            tiles[(ig, g)] = label_tile(res, f"ig {ig}  g {g}  chg {change:.0f}  chk {score:.2f}")
    sheet = build_sheet(img, tiles, image_guidance, text_guidance)
    sheet_path = out / "contact_sheet.png"
    sheet.save(sheet_path)
    return sheet_path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("picture")
    ap.add_argument("instruction")
    ap.add_argument("--steps", type=int, default=None, help="default: imageedit.steps from multimodal.yaml")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--max-side", type=int, default=None, help="default: imageedit.max_side from multimodal.yaml")
    ap.add_argument("--out", default=None, help="folder for the tiles and the contact sheet (default runs/tune_edit)")
    a = ap.parse_args()
    if not Path(a.picture).exists():
        raise SystemExit(f"no such picture: {a.picture}")
    mm = load_mm_config()
    ie = mm["imageedit"]
    freed = unload_ollama_models(mm["ollama_url"]) if ie.get("free_gpu", True) else []
    if freed:
        print("unloaded from Ollama to free the GPU:", ", ".join(freed))
    engine = DiffusersEditEngine(mm["models_dir"], ie["folder"], ie["offload"])
    print(f'editing {a.picture} with "{a.instruction}" (seed {a.seed})')
    sheet = run_grid(engine, Path(a.picture), a.instruction, a.steps or ie["steps"], a.seed, a.max_side or ie["max_side"], a.out)
    print(f"\ncontact sheet: {sheet}\nOpen it, pick the tile that looks best, and tell me its image/text guidance numbers.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())