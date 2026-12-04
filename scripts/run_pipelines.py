"""Run the multi-component fixed pipelines (retrieval, verifier, calculator) on the eval splits.

    ollama pull all-minilm
    python scripts/run_pipelines.py --limit 8        # smoke test
    python scripts/run_pipelines.py                  # rag-small, rag-large, full (+ calc-small), dev and test

Prints per-bucket accuracy / latency / cost, retrieval recall@k on the moderate bucket,
calculator failure rate, and the verifier's catch rate and false-alarm rate.
Run plugged in, with the same Ollama server settings as the baselines.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from neuroroute.clients import BackendError, load_config, make_client  # noqa: E402
from neuroroute.components.retriever import Retriever  # noqa: E402
from neuroroute.eval.baselines import format_table, summarize  # noqa: E402
from neuroroute.eval.dataset import BUCKETS, load_jsonl  # noqa: E402
from neuroroute.eval.pipelines import run_calc, run_rag  # noqa: E402

ALL = ["rag-small", "rag-medium", "rag-large", "full", "calc-small", "calc-medium"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--splits", nargs="+", default=["dev", "test"])
    ap.add_argument("--pipelines", nargs="+", default=ALL, choices=ALL)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--out-dir", default=str(ROOT / "data/results"))
    args = ap.parse_args()

    cfg = load_config(args.config) if args.config else load_config()
    client = make_client(cfg)
    try:
        retriever = Retriever.from_config(cfg, client.backend)
    except BackendError as e:
        print(f"ERROR: {e}\n(is the embedder pulled? `ollama pull {cfg.embedder.name}`)")
        return 2
    print(f"retriever ready: {len(retriever.passages)} passages, embedder {cfg.embedder.name} (CPU)")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for split in args.splits:
        queries = load_jsonl(ROOT / f"data/eval/{split}.jsonl")
        if args.limit:
            groups = [[q for q in queries if q.bucket == b] for b in BUCKETS]
            queries = [g[i] for i in range(max(map(len, groups))) for g in groups if i < len(g)][: args.limit]
        summaries, notes = {}, []
        for p in args.pipelines:
            print(f"\n[{split}] {p}")
            show = lambda r: print(f"  {r.qid:26s} {'ok ' if r.correct else 'XX '} {r.latency_ms:7.0f} ms")  # noqa: E731
            if p.startswith("calc-"):
                qs = [q for q in queries if q.bucket == "reasoning"]
                results = run_calc(client, qs, p.split("-", 1)[1], on_result=show)
                fails = sum(1 for r in results if r.extra.get("tool_error"))
                notes.append(f"{p}: tool errors on {fails}/{len(results)} programs")
            else:
                slot = {"rag-small": "small", "rag-medium": "medium"}.get(p, "large")
                if p.startswith("calc-"):
                    qs = [q for q in queries if q.bucket == "reasoning"]
                    results = run_calc(client, qs, p.split("-", 1)[1], on_result=show)
                    fails = sum(1 for r in results if r.extra.get("tool_error"))
                    notes.append(f"{p}: tool errors on {fails}/{len(results)} programs")
                results = run_rag(client, retriever, queries, slot, args.k, verify=(p == "full"), on_result=show)
                mod = [r for r in results if "gold_in_topk" in r.extra]
                if mod:
                    notes.append(f"{p}: retrieval recall@{args.k} on moderate = "
                                 f"{sum(r.extra['gold_in_topk'] for r in mod)}/{len(mod)}")
                if p == "full":
                    v = [r for r in results if r.extra.get("verdict") is not None]
                    bad, good = [r for r in v if not r.correct], [r for r in v if r.correct]
                    notes.append(
                        f"full: verifier flagged {sum(not r.extra['verdict'] for r in bad)}/{len(bad)} wrong answers "
                        f"(catch rate) and {sum(not r.extra['verdict'] for r in good)}/{len(good)} correct answers "
                        f"(false alarms); unparseable verdicts: {len(results) - len(v)}")
            summaries[p] = summarize(results)
            suffix = f"_limit{args.limit}" if args.limit else ""
            (out_dir / f"pipeline_{p}_{split}{suffix}.json").write_text(json.dumps({
                "split": split, "pipeline": p, "limit": args.limit, "summary": summaries[p],
                "results": [r.to_dict() for r in results]}, indent=2) + "\n")
        print(f"\n=== {split} ===")
        print(format_table(summaries))
        print("\n" + "\n".join(notes))
    return 0


if __name__ == "__main__":
    sys.exit(main())