"""Compare ways of asking a vision model whether an edit worked, on a picture pair you already have. Nothing is edited or saved.

    python scripts/try_critic.py ORIGINAL.png EDITED.png "add one more monkey" [--model qwen3-vl:4b-instruct --model other:tag]

For each model it asks three ways and prints every answer and its time, so you can see which one agrees with your own eyes:
  A  side by side, 'describe LEFT, describe RIGHT, verdict' (what the app does now)
  B  side by side, but it must LIST each relevant item with where it is before counting (counting is where small models slip)
  C  each picture on its own, no comparison (a model cannot confuse the two pictures if it only ever sees one)
  D  C's idea made into a verdict: describe each picture alone, then compare the two written descriptions (what the app now does)
It also prints how the pixels changed (how much of the picture, and the biggest connected patch), which is what a real 'add a monkey' should show
as one patch and a mere re-draw should not. Paste the whole output back: it is the data the next change is decided on.
Needs Ollama running with the model(s) pulled.
"""

from __future__ import annotations

import argparse
import re
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from neuroroute.multimodal.config import load_mm_config  # noqa: E402
from neuroroute.multimodal.tools.imageedit import JUDGE_PROMPT, change_amount, judge_edit, parse_verdict, prepare_image, side_by_side  # noqa: E402
from neuroroute.multimodal.tools.vision import OllamaVision  # noqa: E402

LISTED = ("You are checking an image edit. The LEFT picture is the original. The RIGHT picture is the edited version. "
          'The instruction was: "{instruction}". Work like this and reply in exactly this form:\n'
          "LEFT: list every item relevant to the instruction, one per entry, each with where it is (for example: monkey 1 on the left of the branch; monkey 2 on the right). Then write the count.\n"
          "RIGHT: the same list and count for the RIGHT picture. Do not count tails, shadows or reflections as separate items.\n"
          "VERDICT: YES only if the RIGHT picture has the change that was asked for and the LEFT one does not, otherwise NO.")
SINGLE = ('A picture editor was told: "{instruction}". Look at this ONE picture. List every item that matters for that instruction, one per entry, '
          "each with where it is, and then write how many there are. Do not count tails, shadows or reflections as separate items.")


def patches(before, after) -> str:
    """How much of the picture changed strongly, and the biggest connected patch of strong change (in 16-pixel blocks)."""
    from PIL import Image, ImageChops
    b = before.convert("L")
    a = after.convert("L").resize(b.size)
    d = ImageChops.difference(a, b)
    bs = 16
    w, h = d.size[0] // bs, d.size[1] // bs
    hot = [[d.crop((x * bs, y * bs, x * bs + bs, y * bs + bs)).resize((1, 1), Image.BOX).getpixel((0, 0)) > 30 for x in range(w)] for y in range(h)]
    seen, best = set(), 0
    for y in range(h):
        for x in range(w):
            if hot[y][x] and (x, y) not in seen:
                stack, n = [(x, y)], 0
                seen.add((x, y))
                while stack:
                    cx, cy = stack.pop()
                    n += 1
                    for nx, ny in ((cx + 1, cy), (cx - 1, cy), (cx, cy + 1), (cx, cy - 1)):
                        if 0 <= nx < w and 0 <= ny < h and hot[ny][nx] and (nx, ny) not in seen:
                            seen.add((nx, ny))
                            stack.append((nx, ny))
                best = max(best, n)
    total = max(1, w * h)
    return f"{100 * sum(map(sum, hot)) / total:.1f}% of the picture changed strongly; biggest connected patch {100 * best / total:.1f}% of it"


def ask(judge, img, question: str, tmp: Path) -> tuple[str, float]:
    t0 = time.time()
    try:
        img.save(tmp)
        r = judge.ask(tmp, question)
        raw = (r.get("message") or {}).get("content", "") or ""
    except Exception as e:  # noqa: BLE001
        raw = f"(failed: {e.__class__.__name__}: {e})"
    return re.sub(r"<think>.*?</think>\s*", "", raw, flags=re.S).strip(), time.time() - t0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("original", type=Path)
    ap.add_argument("edited", type=Path)
    ap.add_argument("instruction")
    ap.add_argument("--model", action="append", help="an Ollama model to try; repeat for several (default: the one in multimodal.yaml)")
    ap.add_argument("--max-side", type=int, default=512)
    a = ap.parse_args()
    from PIL import Image
    mm = load_mm_config()
    v = mm["vision"]
    before, _ = prepare_image(a.original, a.max_side, 16)
    with Image.open(a.edited) as im:
        after = im.convert("RGB").copy()
    print(f"pixels: mean change {change_amount(a.original, a.edited):.1f} / 255; {patches(before, after)}\n")
    tmp = Path(tempfile.mkdtemp()) / "x.png"
    for model in a.model or [v["model"]]:
        judge = OllamaVision(mm["ollama_url"], model, v["max_side"], v["num_predict"], v["keep_alive"], v["timeout_s"])
        print(f"===== {model} =====")
        pair = side_by_side(before, after)
        for name, prompt in (("A current", JUDGE_PROMPT), ("B listed", LISTED)):
            raw, s = ask(judge, pair, prompt.format(instruction=a.instruction), tmp)
            print(f"--- {name} ({s:.1f} s) -> verdict {parse_verdict(raw)}\n{raw}\n")
        for name, img in (("C original alone", before), ("C edited alone", after)):
            raw, s = ask(judge, img, SINGLE.format(instruction=a.instruction), tmp)
            print(f"--- {name} ({s:.1f} s)\n{raw}\n")
        t0 = time.time()
        verdict, raw = judge_edit(judge, before, after, a.instruction, tmp)
        print(f"--- D describe each alone, then compare the two descriptions: what the app now does ({time.time() - t0:.1f} s) -> verdict {verdict}\n{raw}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())