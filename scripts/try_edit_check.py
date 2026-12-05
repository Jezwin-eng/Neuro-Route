"""Test the edit judge on a picture pair you already have, without redoing the edit.

    python scripts/try_edit_check.py ORIGINAL.png EDITED.png "add one more monkey"

Shows both pictures side by side to the vision model (the one in multimodal.yaml) and prints its answer, so you can see whether it agrees
with your own eyes before relying on it. Needs Ollama running with the vision model pulled. Nothing is changed or saved.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from neuroroute.multimodal.config import load_mm_config  # noqa: E402
from neuroroute.multimodal.tools.imageedit import change_amount, judge_edit, next_instruction, parse_fix, prepare_image  # noqa: E402
from neuroroute.multimodal.tools.vision import OllamaVision  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("original", type=Path)
    ap.add_argument("edited", type=Path)
    ap.add_argument("instruction")
    ap.add_argument("--max-side", type=int, default=512, help="the size the edit ran at (default 512)")
    a = ap.parse_args()
    from PIL import Image
    mm = load_mm_config()
    v = mm["vision"]
    judge = OllamaVision(mm["ollama_url"], v["model"], v["max_side"], v["num_predict"], v["keep_alive"], v["timeout_s"])
    before, _ = prepare_image(a.original, a.max_side, 16)
    with Image.open(a.edited) as im:
        after = im.convert("RGB").copy()
    print(f"pixels changed on average: {change_amount(a.original, a.edited):.1f} / 255   (the pixel check alone passes anything above 3)")
    tmp = Path(tempfile.mkdtemp()) / "pair.png"
    t0 = time.time()
    verdict, raw = judge_edit(judge, before, after, a.instruction, tmp)
    print(f"vision model ({v['model']}), {time.time() - t0:.1f} s: {raw or '(no answer: is Ollama running and the model pulled?)'}")
    if verdict is False:
        fix = parse_fix(raw)
        print("fix hint from the critic:", fix or "(none usable: the next round would use a fixed stronger wording)")
        print("instruction for the next round:", next_instruction(a.instruction, fix, 1))
    print({True: "verdict: the edit FOLLOWED the instruction", False: "verdict: the edit did NOT follow the instruction (the system would retry, up to imageedit.max_rounds times)",
           None: "verdict: no clear answer (the system would keep the pixel-check score)"}[verdict])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())