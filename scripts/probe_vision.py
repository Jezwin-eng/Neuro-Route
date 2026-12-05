"""Show exactly what the vision model returns for one image, with and without the thinking switch.

    python scripts/probe_vision.py path/to/image.jpg ["question"]

Use it when a describe_image step fails with 'returned no text': it prints the raw reply fields, not the image."""

from __future__ import annotations

import json
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from neuroroute.multimodal.config import load_mm_config  # noqa: E402
from neuroroute.multimodal.tools.vision import prepare_image  # noqa: E402


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    img, q = Path(sys.argv[1]), (sys.argv[2] if len(sys.argv) > 2 else "Describe this image in detail.")
    mm = load_mm_config()
    url, model = mm["ollama_url"].rstrip("/"), mm["vision"]["model"]
    b64 = prepare_image(img, int(mm["vision"].get("max_side", 1024)))
    for label, extra, n in (("think=False, 400 tokens", {"think": False}, 400), ("think=False, 1200 tokens", {"think": False}, 1200),
                            ("no think key, 1200 tokens", {}, 1200)):
        body = {"model": model, "stream": False, "keep_alive": "2m", **extra,
                "messages": [{"role": "user", "content": q, "images": [b64]}],
                "options": {"temperature": 0, "num_predict": n, "num_ctx": 4096}}
        req = urllib.request.Request(f"{url}/api/chat", json.dumps(body).encode(), {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=240) as r:
                d = json.load(r)
        except Exception as e:  # noqa: BLE001
            print(f"[{label}] FAILED: {e}")
            continue
        m = d.get("message") or {}
        print(f"[{label}] done_reason={d.get('done_reason')} eval_count={d.get('eval_count')} prompt_tokens={d.get('prompt_eval_count')}")
        print(f"   content ({len(m.get('content') or '')} chars): {(m.get('content') or '')[:300]!r}")
        print(f"   thinking ({len(m.get('thinking') or '')} chars): {(m.get('thinking') or '')[:200]!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())