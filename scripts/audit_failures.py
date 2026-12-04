"""List the DEV queries a pipeline got wrong, with gold, output and verifier verdict, so you can tell
real model errors from scoring (rubric) false negatives.

    python scripts/audit_failures.py                       # rag-large on dev
    python scripts/audit_failures.py --pipeline full --bucket moderate

Dev only, on purpose: test rubrics must not be read against outputs and then adjusted.
"""

from __future__ import annotations

import argparse
import json
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from neuroroute.eval.dataset import load_jsonl  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pipeline", default="rag-large")
    ap.add_argument("--bucket", default=None)
    ap.add_argument("--results-dir", default=str(ROOT / "data/results"))
    args = ap.parse_args()

    path = Path(args.results_dir) / f"pipeline_{args.pipeline}_dev.json"
    if not path.exists():
        path = Path(args.results_dir) / f"baseline_{args.pipeline.removeprefix('always-')}_dev.json"
    payload = json.loads(path.read_text())
    queries = {q.id: q for q in load_jsonl(ROOT / "data/eval/dev.jsonl")}
    wrap = lambda s, n=100: "\n      ".join(textwrap.wrap(s.replace("\n", " "), n)) or "(empty)"  # noqa: E731

    rows = payload["results"]
    wrong = [r for r in rows if not r["correct"] and (args.bucket in (None, r["bucket"]))]
    print(f"{args.pipeline} dev: {len(wrong)} wrong of {len(rows)}  ({path.name})\n")
    for r in wrong:
        q = queries[r["qid"]]
        ex = r.get("extra", {})
        print(f"[{r['qid']}] bucket={r['bucket']}  gold_in_topk={ex.get('gold_in_topk')}  "
              f"verifier_agrees={ex.get('verdict')}  verifier_score={ex.get('verifier_score')}")
        print("  Q:   " + wrap(q.question))
        print(f"  gold ({q.kind}): " + wrap(json.dumps(q.gold, ensure_ascii=False), 90))
        print("  OUT: " + wrap(r["output"], 100))
        print()

    scored = [r for r in rows if r.get("extra", {}).get("verifier_score") is not None]
    if scored:
        for label, grp in (("correct", [r for r in scored if r["correct"]]), ("wrong", [r for r in scored if not r["correct"]])):
            if grp:
                vals = sorted(r["extra"]["verifier_score"] for r in grp)
                print(f"verifier_score on {label} answers (n={len(grp)}): min {vals[0]:.2f}  median {vals[len(vals)//2]:.2f}  max {vals[-1]:.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())