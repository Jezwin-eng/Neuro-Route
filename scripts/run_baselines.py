"""Run the fixed always-<slot> baselines on the eval splits and cache every output.

    python scripts/run_baselines.py --limit 5          # smoke test first
    python scripts/run_baselines.py                    # small, medium, large on dev and test

BEFORE running for real:
  * plug in the charger (battery halves CPU speed)
  * fix Ollama server settings (OLLAMA_FLASH_ATTENTION, OLLAMA_KV_CACHE_TYPE): the cache
    key does not include them, so changing them later silently mixes configurations
  * nothing else heavy on the GPU/CPU

One slot at a time, all queries, so each model loads once (warm latency). The cache makes
reruns free; results (with outputs and measured latency/cost) go to data/results/.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from neuroroute.clients import BackendError, load_config, make_client  # noqa: E402
from neuroroute.eval.baselines import format_table, run_single_slot, summarize  # noqa: E402
from neuroroute.eval.dataset import BUCKETS, load_jsonl  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--splits", nargs="+", default=["dev", "test"])
    ap.add_argument("--slots", nargs="+", default=["small", "medium", "large"])
    ap.add_argument("--limit", type=int, default=None, help="only the first N queries per split (smoke test)")
    ap.add_argument("--out-dir", default=str(ROOT / "data/results"))
    args = ap.parse_args()

    cfg = load_config(args.config) if args.config else load_config()
    client = make_client(cfg)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        version = client.backend.version()  # type: ignore[attr-defined]
    except (BackendError, AttributeError) as e:
        print(f"ERROR: {e}")
        return 2

    for slot in args.slots:
        if cfg.slots[slot].measurement_stale:
            print(f"WARNING: no valid measurement for {cfg.slots[slot].name}; run scripts/measure.py first")

    for split in args.splits:
        queries = load_jsonl(ROOT / f"data/eval/{split}.jsonl")
        if args.limit:
            # round-robin across buckets so a smoke test touches every bucket
            groups = [[q for q in queries if q.bucket == b] for b in BUCKETS]
            rr = [g[i] for i in range(max(map(len, groups))) for g in groups if i < len(g)]
            queries = rr[: args.limit]
        summaries = {}
        for slot in args.slots:
            print(f"\n[{split}] always-{slot} ({cfg.slots[slot].name}), {len(queries)} queries")
            results = run_single_slot(
                client, queries, slot,
                on_result=lambda r: print(f"  {r.qid:24s} {'ok ' if r.correct else 'XX '} {r.latency_ms:7.0f} ms{' (cached)' if r.cached else ''}"),
            )
            summaries[f"always-{slot}"] = summarize(results)
            payload = {
                "split": split, "slot": slot, "model": cfg.slots[slot].name,
                "ollama_version": version,
                "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "limit": args.limit,
                "summary": summaries[f"always-{slot}"],
                "results": [r.to_dict() for r in results],
            }
            suffix = f"_limit{args.limit}" if args.limit else ""
            (out_dir / f"baseline_{slot}_{split}{suffix}.json").write_text(json.dumps(payload, indent=2) + "\n")
        print(f"\n=== {split} ===")
        print(format_table(summaries))
    return 0


if __name__ == "__main__":
    sys.exit(main())
