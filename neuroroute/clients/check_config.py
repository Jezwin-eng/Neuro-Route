"""python -m neuroroute.clients.check_config [path/to/models.yaml]

Run after every model change. Exits non-zero if any ERROR is found.
"""

from __future__ import annotations

import sys

from .config import DEFAULT_CONFIG, load_config
from .hardware import check_slots, est_footprint_gb

CHECKLIST = """
Manual checklist for a swapped model (these need real measurements):
  [ ] Speed: run scripts/measure.py (writes measurements.json)
  [ ] small only: >=95% schema-valid planner JSON on the dev prompts
  [ ] Real tier gap vs the next tier down on the dev set
  [ ] A GGUF / Ollama build exists
  [ ] Redo for that slot: baseline cache, size_weight, confidence calibration, escalation threshold
"""


def main(argv: list[str]) -> int:
    path = argv[1] if len(argv) > 1 else DEFAULT_CONFIG
    cfg = load_config(path)
    print(f"Config: {path}")
    for n, s in cfg.slots.items():
        if s.same_weights_as:
            print(f"  {n:9s} -> same weights as {s.same_weights_as} (own prompt: {s.prompt})")
        else:
            print(f"  {n:9s} {s.name:24s} {s.device:3s} est {est_footprint_gb(cfg, s):4.1f} GB  ctx={s.ctx}  tok/s={s.measured_tok_s}")
    findings = check_slots(cfg)
    print()
    for f in findings:
        print(f)
    if not findings:
        print("No findings.")
    print(CHECKLIST)
    return 1 if any(f.level == "ERROR" for f in findings) else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
