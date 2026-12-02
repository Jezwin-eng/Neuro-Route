"""Build the eval set (run once, with network access), then commit data/eval and data/corpus.

    python scripts/build_eval_set.py
    python scripts/build_eval_set.py --gsm8k path/to/test.jsonl --squad path/to/dev-v1.1.json   # offline

Composition (default): 20 easy + 20 high-risk (hand-written, data/handwritten/),
25 reasoning (GSM8K test), 25 moderate (SQuAD v1.1 dev) = 90 queries,
split 50/50 per bucket into dev (calibration) and test (final report). Seeded.

Writes: data/eval/dev.jsonl, data/eval/test.jsonl, data/eval/manifest.json,
        data/corpus/passages.jsonl (retrieval corpus for Phase 2).
Raw downloads go to data/raw/ (git-ignored).
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from neuroroute.eval.builders import parse_gsm8k, parse_squad  # noqa: E402
from neuroroute.eval.dataset import by_split, load_jsonl, save_jsonl, split_stratified  # noqa: E402

GSM8K_URL = "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl"
SQUAD_URL = "https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v1.1.json"


def fetch(url: str, dest: Path) -> Path:
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    (dest.parent / ".gitignore").write_text("*\n!.gitignore\n")
    print(f"downloading {url}")
    try:
        urllib.request.urlretrieve(url, dest)
    except Exception as e:  # noqa: BLE001
        sys.exit(f"Download failed ({e}). Download it manually to {dest} (or pass --gsm8k/--squad).")
    return dest


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gsm8k", default=None)
    ap.add_argument("--squad", default=None)
    ap.add_argument("--n-reasoning", type=int, default=25)
    ap.add_argument("--n-moderate", type=int, default=25)
    ap.add_argument("--n-distractors", type=int, default=250)
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()

    gsm_path = Path(args.gsm8k) if args.gsm8k else fetch(GSM8K_URL, ROOT / "data/raw/gsm8k_test.jsonl")
    squad_path = Path(args.squad) if args.squad else fetch(SQUAD_URL, ROOT / "data/raw/squad_dev-v1.1.json")

    reasoning = parse_gsm8k(gsm_path.read_text(encoding="utf-8").splitlines(), args.n_reasoning, args.seed)
    moderate, passages = parse_squad(json.loads(squad_path.read_text(encoding="utf-8")),
                                     args.n_moderate, args.n_distractors, args.seed)
    easy = load_jsonl(ROOT / "data/handwritten/easy.jsonl")
    highrisk = load_jsonl(ROOT / "data/handwritten/highrisk.jsonl")

    queries = split_stratified(easy + moderate + reasoning + highrisk, dev_frac=0.5, seed=args.seed)
    ids = [q.id for q in queries]
    assert len(ids) == len(set(ids)), "duplicate query ids"

    for split in ("dev", "test"):
        save_jsonl(by_split(queries, split), ROOT / f"data/eval/{split}.jsonl")
    corpus = ROOT / "data/corpus/passages.jsonl"
    corpus.parent.mkdir(parents=True, exist_ok=True)
    corpus.write_text("\n".join(json.dumps(p, ensure_ascii=False) for p in passages) + "\n", encoding="utf-8")

    manifest = {
        "seed": args.seed,
        "counts": {s: dict(Counter(q.bucket for q in by_split(queries, s))) for s in ("dev", "test")},
        "n_passages": len(passages),
        "sources": {"reasoning": "GSM8K test (MIT)", "moderate": "SQuAD v1.1 dev (CC BY-SA 4.0)",
                    "easy+highrisk": "hand-written (data/handwritten)"},
    }
    (ROOT / "data/eval/manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
