"""Compare every fixed system found in data/results/ and measure what a perfect per-bucket router could gain.

    python scripts/compare_fixed.py                       # all systems, dev and test
    python scripts/compare_fixed.py --exclude rag-medium  # leave a stale system out

Reads baseline_<slot>_<split>.json and pipeline_<name>_<split>.json (full runs only, not --limit runs).
Latencies are the measured wall-clock of each call; model swaps between systems are NOT included,
so a policy that mixes medium and large understates its cost until it is run live.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from neuroroute.eval.dataset import BUCKETS  # noqa: E402
from neuroroute.eval.stats import paired_diff_ci  # noqa: E402

TOLERANCE = 0.05   # a system within 5 accuracy points of the bucket's best counts as "as accurate"; then pick the fastest


def load_systems(results_dir: Path, exclude: set[str]) -> dict[str, dict[str, dict[str, dict]]]:
    """-> {split: {system: {qid: result_dict}}}"""
    out: dict[str, dict[str, dict[str, dict]]] = {"dev": {}, "test": {}}
    for path in sorted(results_dir.glob("*.json")):
        if path.name.startswith(("baseline_", "pipeline_")):
            payload = json.loads(path.read_text())
            if payload.get("limit") or "results" not in payload or not payload["results"]:
                continue
            split = payload["split"]
            name = payload["results"][0]["pipeline"]
            if name in exclude or split not in out:
                continue
            out[split][name] = {r["qid"]: r for r in payload["results"]}
    return out


def bucket_of(systems: dict[str, dict[str, dict]]) -> dict[str, str]:
    qb: dict[str, str] = {}
    for rs in systems.values():
        for qid, r in rs.items():
            qb[qid] = r["bucket"]
    return qb


def agg(rows: list[dict]) -> tuple[float, float, float]:
    return (mean(r["correct"] for r in rows), mean(r["latency_ms"] for r in rows), mean(r["cost_proxy"] for r in rows))


def print_table(split: str, systems: dict[str, dict[str, dict]]) -> None:
    print(f"\n=== {split}: all fixed systems ===")
    head = f"{'system':14s} " + " ".join(f"{b:>22s}" for b in ("overall", *BUCKETS))
    print(head)
    print(f"{'':14s} " + " ".join(f"{'acc   lat ms    cost':>22s}" for _ in range(len(BUCKETS) + 1)))
    for name, rs in systems.items():
        cells = []
        for b in ("overall", *BUCKETS):
            rows = [r for r in rs.values() if b == "overall" or r["bucket"] == b]
            if not rows:
                cells.append(f"{'-':>22s}")
                continue
            a, l, c = agg(rows)
            cells.append(f"{a:6.1%} {l:7.0f} {c:7.0f}")
        print(f"{name:14s} " + " ".join(f"{c:>22s}" for c in cells))


def oracle(systems: dict[str, dict[str, dict]], qids: list[str]) -> list[dict]:
    """Per query: the fastest correct system; if none is correct, the fastest system (counted wrong)."""
    out = []
    for qid in qids:
        cands = [(r["correct"], r) for rs in systems.values() if (r := rs.get(qid))]
        right = [r for ok, r in cands if ok]
        pool = right or [r for _, r in cands]
        best = min(pool, key=lambda r: r["latency_ms"])
        out.append({**best, "correct": bool(right)})
    return out


def pick_policy(dev: dict[str, dict[str, dict]]) -> dict[str, str]:
    """For each bucket: among systems within TOLERANCE of the best dev accuracy, take the lowest mean latency."""
    policy = {}
    for b in BUCKETS:
        stats = {}
        for name, rs in dev.items():
            rows = [r for r in rs.values() if r["bucket"] == b]
            if rows:
                stats[name] = agg(rows)
        if not stats:
            continue
        best_acc = max(a for a, _, _ in stats.values())
        ok = {n: s for n, s in stats.items() if s[0] >= best_acc - TOLERANCE - 1e-9}
        policy[b] = min(ok, key=lambda n: ok[n][1])
    return policy


def apply_policy(policy: dict[str, str], systems: dict[str, dict[str, dict]]) -> list[dict]:
    rows = []
    for name in set(policy.values()):
        for r in systems.get(name, {}).values():
            if policy.get(r["bucket"]) == name:
                rows.append(r)
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default=str(ROOT / "data/results"))
    ap.add_argument("--exclude", nargs="*", default=[])
    ap.add_argument("--reference", nargs="+", default=["always-medium", "always-large", "full"],
                    help="fixed systems the bucket policy is compared against (paired bootstrap CI)")
    args = ap.parse_args()

    data = load_systems(Path(args.results_dir), set(args.exclude))
    if not data["dev"]:
        print("no full-run result files found in", args.results_dir)
        return 2
    for split in ("dev", "test"):
        if data[split]:
            print_table(split, data[split])

    # Only compare systems that exist on both splits so the policy chosen on dev can run on test.
    both = {n for n in data["dev"] if n in data["test"]}
    dev = {n: data["dev"][n] for n in both}
    test = {n: data["test"][n] for n in both}
    policy = pick_policy(dev)
    print(f"\n=== bucket policy chosen on DEV only (accuracy within {TOLERANCE:.0%} of best, then fastest) ===")
    for b, n in policy.items():
        a, l, c = agg([r for r in dev[n].values() if r["bucket"] == b])
        print(f"  {b:10s} -> {n:14s}  dev acc {a:6.1%}  lat {l:6.0f} ms  cost {c:6.0f}")

    for split, systems in (("dev (in-sample, optimistic)", dev), ("test (held out)", test)):
        qids = sorted(bucket_of(systems))
        pol = {r["qid"]: r for r in apply_policy(policy, systems)}
        orc = {r["qid"]: r for r in oracle(systems, qids)}
        print(f"\n--- {split}: n={len(qids)} ---")
        print(f"{'system':22s} {'acc':>7s} {'lat ms':>8s} {'cost':>8s}   policy minus system: acc diff [95% CI] | latency diff ms [95% CI]")
        pa, pl, pc = agg([pol[q] for q in qids])
        print(f"{'BUCKET POLICY':22s} {pa:7.1%} {pl:8.0f} {pc:8.0f}")
        oa, ol, oc = agg([orc[q] for q in qids])
        print(f"{'oracle (ceiling)':22s} {oa:7.1%} {ol:8.0f} {oc:8.0f}")
        for ref in args.reference:
            if ref not in systems:
                continue
            ra, rl, rc = agg([systems[ref][q] for q in qids])
            da = paired_diff_ci([float(pol[q]["correct"]) for q in qids], [float(systems[ref][q]["correct"]) for q in qids])
            dl = paired_diff_ci([pol[q]["latency_ms"] for q in qids], [systems[ref][q]["latency_ms"] for q in qids])
            print(f"{ref:22s} {ra:7.1%} {rl:8.0f} {rc:8.0f}   acc {da[0]:+.3f} [{da[1]:+.3f},{da[2]:+.3f}] | lat {dl[0]:+7.0f} [{dl[1]:+7.0f},{dl[2]:+7.0f}]")

    used = sorted(set(policy.values()))
    heavy = [n for n in used if any(k in n for k in ("medium", "large", "full"))]
    if len({("large" if ("large" in n or n == "full") else "medium") for n in heavy}) > 1:
        print("\nNOTE: the policy mixes medium and large; every switch costs ~2.8 s of model swap that is not in these numbers.")
    return 0


if __name__ == "__main__":
    sys.exit(main())