"""Print the real per-query token usage for the slide deck, straight from data/results (no estimates).

    python scripts/deck_numbers.py [--split test]

For each bucket (easy, moderate, reasoning, highrisk) it takes the query with the MEDIAN routed latency (a rule, not a pick),
and prints tokens in/out, latency and correctness for the routed system and for the fixed full pipeline on the same query.
It also prints bucket totals over the whole split.
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(path: Path) -> dict[str, dict]:
    rows = json.loads(path.read_text())["results"]
    return {r["qid"]: r for r in rows}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--dir", default=str(ROOT / "data/results"))
    a = ap.parse_args()
    d = Path(a.dir)
    files = {"routed (cached)": d / f"pipeline_neuroroute_{a.split}.json",
             "routed (live)": d / f"pipeline_neuroroute_{a.split}_live.json",
             "fixed: full pipeline": d / f"pipeline_full_{a.split}.json",
             "fixed: always-medium": d / f"baseline_medium_{a.split}.json",
             "fixed: always-large": d / f"baseline_large_{a.split}.json"}
    data = {k: load(p) for k, p in files.items() if p.exists()}
    for k, p in files.items():
        if k not in data:
            print(f"missing: {p}")
    if "routed (cached)" not in data:
        return 1
    base = data["routed (cached)"]
    print(f"\n=== token usage per query, split={a.split} (tokens_in / tokens_out / latency ms / correct) ===")
    for bucket in ("easy", "moderate", "reasoning", "highrisk"):
        qs = sorted([r for r in base.values() if r["bucket"] == bucket], key=lambda r: r["latency_ms"])
        if not qs:
            continue
        q = qs[(len(qs) - 1) // 2]
        print(f"\n[{bucket}] median-latency query {q['qid']}  (n={len(qs)} in bucket)")
        for name, rows in data.items():
            r = rows.get(q["qid"])
            if r:
                print(f"   {name:24s} in={r['tokens_in']:5d} out={r['tokens_out']:5d} latency={r['latency_ms']:7.0f} ms  correct={r['correct']}"
                      + (f"  plan={r['extra'].get('plan')} stop={r['extra'].get('stop_reason')}" if name.startswith('routed') else ""))
    print(f"\n=== mean tokens per query over the whole split ===")
    for name, rows in data.items():
        v = list(rows.values())
        print(f"   {name:24s} n={len(v):3d} in={statistics.mean(r['tokens_in'] for r in v):7.1f} out={statistics.mean(r['tokens_out'] for r in v):6.1f}"
              f" latency={statistics.mean(r['latency_ms'] for r in v):7.0f} ms")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())