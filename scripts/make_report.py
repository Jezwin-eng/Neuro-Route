"""Build the results tables and the trade-off plot from data/results/*.json. No model calls.

    python scripts/make_report.py --split dev
    python scripts/make_report.py --split test      # only after the single --final run exists

Writes docs/RESULTS_<split>.md and docs/figs/tradeoff_<split>.png. Systems found:
  fixed       baseline_*.json, pipeline_*.json (always-small ... full, rag-*, calc-*)
  neuroroute  pipeline_neuroroute_<split>.json (cached run) and ..._live.json (uncached, shuffled run)
  ablation    pipeline_neuroroute_<split>_noesc.json and ..._abl-<name>.json
Every system is compared on the queries they all share. Latency in cached runs is the originally measured latency
of each call; only the live run includes real medium<->large model-swap time. Cost is a proxy, not money.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from neuroroute.eval.dataset import BUCKETS  # noqa: E402
from neuroroute.eval.stats import bootstrap_ci, paired_diff_ci  # noqa: E402

_NAME = re.compile(r"^(?:baseline|pipeline)_.+?_(dev|test)(_[A-Za-z0-9_\-]+)?\.json$")
MAIN = "neuroroute"


def kind_of(label: str) -> str:
    if label == MAIN or label == f"{MAIN}_live":
        return "neuroroute"
    if label.startswith(MAIN):
        return "ablation"
    return "fixed"


def load_runs(results_dir: Path, split: str) -> dict[str, dict[str, dict]]:
    """-> {label: {qid: result row}}. Partial (--limit) runs are skipped."""
    runs: dict[str, dict[str, dict]] = {}
    for path in sorted(results_dir.glob("*.json")):
        m = _NAME.match(path.name)
        if not m or m.group(1) != split:
            continue
        payload = json.loads(path.read_text())
        if payload.get("limit") or not payload.get("results"):
            continue
        label = payload["results"][0]["pipeline"] + (m.group(2) or "")
        runs[label] = {r["qid"]: r for r in payload["results"]}
    return runs


def restrict_to_reference(runs: dict[str, dict[str, dict]], ref: str) -> tuple[dict[str, dict[str, dict]], list[str], dict[str, int]]:
    """Compare on the reference system's queries. A system that lacks any of them (e.g. calc-*, which only
    answers the reasoning bucket) cannot be compared like for like and is left out, with its coverage reported."""
    ids = sorted(runs[ref])
    partial = {n: len(set(runs[n]) & set(ids)) for n in runs if not set(ids) <= set(runs[n])}
    return {n: r for n, r in runs.items() if n not in partial}, ids, partial


def summarise(runs: dict[str, dict[str, dict]], ids: list[str]) -> list[dict]:
    rows = []
    for name, res in runs.items():
        acc = bootstrap_ci([float(res[q]["correct"]) for q in ids])
        lat = bootstrap_ci([res[q]["latency_ms"] for q in ids])
        per_bucket = {}
        for b in BUCKETS:
            qs = [q for q in ids if res[q]["bucket"] == b]
            per_bucket[b] = mean(float(res[q]["correct"]) for q in qs) if qs else None
        rows.append({"name": name, "kind": kind_of(name), "acc": acc, "lat": lat,
                     "cost": mean(res[q]["cost_proxy"] for q in ids), "per_bucket": per_bucket})
    return rows


def md_table(rows: list[dict], n: int) -> list[str]:
    head = ["system", "accuracy [95% CI]", "latency ms [95% CI]", "cost"] + [b for b in BUCKETS]
    out = [f"| {' | '.join(head)} |", "|" + "|".join(["---"] * len(head)) + "|"]
    for r in sorted(rows, key=lambda r: (r["kind"] != "neuroroute", r["kind"] != "ablation", r["lat"][0])):
        a, l = r["acc"], r["lat"]
        pb = [("-" if r["per_bucket"][b] is None else f"{100 * r['per_bucket'][b]:.0f}%") for b in BUCKETS]
        out.append(f"| {r['name']} | {100 * a[0]:.1f}% [{100 * a[1]:.1f}, {100 * a[2]:.1f}] | "
                   f"{l[0]:.0f} [{l[1]:.0f}, {l[2]:.0f}] | {r['cost']:.0f} | {' | '.join(pb)} |")
    out.append(f"\nn = {n} queries shared by all systems listed.")
    return out


def paired_lines(runs: dict[str, dict[str, dict]], ids: list[str], ref: str) -> list[str]:
    out = [f"| {ref} minus | accuracy diff, points [95% CI] | latency diff ms [95% CI] | cost diff [95% CI] |", "|---|---|---|---|"]
    for name in sorted(runs):
        if name == ref:
            continue
        d_a = paired_diff_ci([float(runs[ref][q]["correct"]) for q in ids], [float(runs[name][q]["correct"]) for q in ids])
        d_l = paired_diff_ci([runs[ref][q]["latency_ms"] for q in ids], [runs[name][q]["latency_ms"] for q in ids])
        d_c = paired_diff_ci([runs[ref][q]["cost_proxy"] for q in ids], [runs[name][q]["cost_proxy"] for q in ids])
        out.append(f"| {name} | {100 * d_a[0]:+.1f} [{100 * d_a[1]:+.1f}, {100 * d_a[2]:+.1f}] | "
                   f"{d_l[0]:+.0f} [{d_l[1]:+.0f}, {d_l[2]:+.0f}] | {d_c[0]:+.0f} [{d_c[1]:+.0f}, {d_c[2]:+.0f}] |")
    return out


def traffic_lines(res: dict[str, dict], ids: list[str]) -> list[str]:
    ex = [res[q].get("extra") or {} for q in ids]
    gate_ok = sum(res[q]["bucket"] == (res[q].get("extra") or {}).get("pred_bucket") for q in ids)
    plans = Counter(e.get("plan") for e in ex)
    stops = Counter(e.get("stop_reason") for e in ex)
    esc = sum(1 for e in ex if e.get("escalations"))
    return [f"- gate accuracy {gate_ok}/{len(ids)}",
            f"- plans chosen: {dict(plans)}",
            f"- stop reasons: {dict(stops)}",
            f"- queries that escalated: {esc}/{len(ids)}"]


# ---- plots -----------------------------------------------------------------------------------------------
BLUE, ORANGE, GREY = "#257de0", "#f47230", "#7a7a7a"   # slots 1 and 2 of the reference categorical palette, plus a neutral
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def short_name(name: str) -> str:
    if not name.startswith(MAIN + "_"):
        return name
    rest = name[len(MAIN) + 1:]
    live = rest.startswith("live")
    rest = rest[4:].lstrip("_") if live else rest
    rest = "no-escalation" if rest == "noesc" else rest.replace("abl-", "")
    if not rest:
        return "neuroroute (live)"
    return f"abl: {rest}" + (" (live)" if live else "")


def _style_axes(ax) -> None:
    ax.set_facecolor("white")
    ax.grid(True, color=GRID, lw=0.8, zorder=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#b0b0b0")
    ax.tick_params(colors=INK2, labelsize=9)


def plot(rows: list[dict], path: Path, split: str, n: int) -> bool:
    """Accuracy vs latency and vs cost: the routed system (cached and live) and the fixed pipelines.
    Ablations are in plot_ablations(): they sit almost on top of the routed system and would hide each other here."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.text import Text
    except ImportError:
        print("matplotlib not installed: skipping the plots")
        return False
    rows = [r for r in rows if r["kind"] != "ablation"]

    def style(r):
        if r["name"] == MAIN:
            return BLUE, "o", True
        if r["name"] == f"{MAIN}_live":
            return BLUE, "o", False
        return GREY, "s", True

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2), dpi=160, facecolor="white")
    for ax, key, xlabel in ((axes[0], "lat", "mean latency per query (ms)"), (axes[1], "cost", "mean cost proxy per query")):
        _style_axes(ax)
        xs = [r["lat"][0] if key == "lat" else r["cost"] for r in rows]
        lo, hi = min(xs), max(xs)
        pad = (hi - lo) * 0.08 or 1.0
        ax.set_xlim(lo - pad, hi + pad * 1.6)
        ax.set_ylim(min(100 * r["acc"][1] for r in rows) - 4, 103)
        for r, x in zip(rows, xs):
            colour, marker, filled = style(r)
            ax.plot([x, x], [100 * r["acc"][1], 100 * r["acc"][2]], color=colour, lw=1, alpha=0.5, zorder=1)
            ax.scatter([x], [100 * r["acc"][0]], s=70, marker=marker, facecolors=colour if filled else "white",
                       edgecolors=colour, linewidths=1.8, zorder=3)
        fig.canvas.draw()                               # text extents are needed to keep labels from overlapping
        boxes: list = []
        marks = [ax.transData.transform((x, 100 * r["acc"][0])) for r, x in zip(rows, xs)]
        right_first = [(9, 7), (9, -15), (-9, 7), (-9, -15), (9, 22), (9, -30), (-9, 22), (-9, -30), (9, 38), (-9, 38)]
        left_first = [(-dx, dy) for dx, dy in right_first]        # the cached router label goes left, the live one right
        rend = fig.canvas.get_renderer()
        for r, x in sorted(zip(rows, xs), key=lambda t: (-t[0]["acc"][0], t[1])):
            y = 100 * r["acc"][0]
            offsets = left_first if r["name"] == MAIN else right_first
            for dx, dy in offsets:
                t = ax.annotate(short_name(r["name"]), (x, y), textcoords="offset points", xytext=(dx, dy), fontsize=8.5, color=INK,
                                ha="left" if dx > 0 else "right",
                                arrowprops={"arrowstyle": "-", "color": "#b0b0b0", "lw": 0.6, "shrinkA": 0, "shrinkB": 5})
                t.update_positions(rend)                                   # place the text, then measure the text alone:
                bb = Text.get_window_extent(t, rend).expanded(1.1, 1.25)    # the leader arrow would touch its own marker
                inside = ax.get_window_extent().contains(bb.x0, bb.y0) and ax.get_window_extent().contains(bb.x1, bb.y1)
                if inside and not any(bb.overlaps(o) for o in boxes) and not any(bb.contains(*m) for m in marks):
                    boxes.append(bb)
                    break
                t.remove()
            else:
                t = ax.annotate(short_name(r["name"]), (x, y), textcoords="offset points", xytext=right_first[0], fontsize=8.5, color=INK)
                boxes.append(t.get_window_extent())
        ax.set_xlabel(xlabel, color=INK2)
        ax.set_ylabel("accuracy (%)", color=INK2)
    handles = [plt.Line2D([], [], color=BLUE, marker="o", ls="", markersize=8, markerfacecolor=BLUE, markeredgewidth=1.8, label="NeuroRoute (cached run)"),
               plt.Line2D([], [], color=BLUE, marker="o", ls="", markersize=8, markerfacecolor="white", markeredgewidth=1.8, label="NeuroRoute (live run)"),
               plt.Line2D([], [], color=GREY, marker="s", ls="", markersize=8, markerfacecolor=GREY, markeredgewidth=1.8, label="fixed pipelines")]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, fontsize=9, labelcolor=INK, bbox_to_anchor=(0.5, 0.95))
    fig.suptitle(f"Accuracy vs latency and cost, {split} split (n={n}); up and to the left is better", color=INK, fontsize=12, x=0.5, y=0.99)
    fig.text(0.5, 0.005, "Whiskers: bootstrap 95% CI of accuracy. Cost is a token-based proxy. Cached runs reuse measured latencies; "
             "only the live run includes model-swap time.", ha="center", fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 0.92))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return True

def plot_ablations(runs: dict[str, dict[str, dict]], ids: list[str], path: Path, split: str) -> bool:
    """Forest plot: each ablation minus the full system on the same queries (cached vs cached, live vs live)."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    items = []
    for name in sorted(runs):
        if kind_of(name) != "ablation":
            continue
        ref = f"{MAIN}_live" if name.startswith(f"{MAIN}_live") else MAIN
        if ref not in runs:
            continue
        lat = paired_diff_ci([runs[name][q]["latency_ms"] for q in ids], [runs[ref][q]["latency_ms"] for q in ids])
        acc = paired_diff_ci([100.0 * float(runs[name][q]["correct"]) for q in ids], [100.0 * float(runs[ref][q]["correct"]) for q in ids])
        label = short_name(name).replace("abl: ", "") + (" (live)" if ref != MAIN and "(live)" not in short_name(name) else "")
        items.append((label if "(live)" in label else label + " (cached)", lat, acc))
    if not items:
        return False
    items.sort(key=lambda t: -t[1][0])
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 0.9 + 0.62 * len(items) + 1.6), dpi=160, facecolor="white", sharey=True)
    ys = list(range(len(items)))[::-1]
    for ax, idx, unit, title in ((axes[0], 1, "ms", "latency: positive = slower than the full system"),
                                 (axes[1], 2, "pts", "accuracy: negative = less accurate than the full system")):
        _style_axes(ax)
        ax.axvline(0, color=INK2, lw=1, zorder=2)
        for (label, lat, acc), y in zip(items, ys):
            m, lo, hi = (lat, acc)[idx - 1]
            ax.plot([lo, hi], [y, y], color=ORANGE, lw=2, alpha=0.55, zorder=3)
            ax.scatter([m], [y], s=70, marker="D", facecolors="white", edgecolors=ORANGE, linewidths=1.8, zorder=4)
            ax.annotate(f"{m:+.0f} {unit}" if unit == "ms" else f"{m:+.1f} {unit}", (hi, y), textcoords="offset points", xytext=(8, -3),
                        fontsize=8.5, color=INK)
        ax.set_title(title, color=INK2, fontsize=9.5, loc="left")
        lo_all = min(t[idx][1] for t in items)
        hi_all = max(t[idx][2] for t in items)
        pad = (hi_all - lo_all) * 0.08 or 1.0
        ax.set_xlim(min(lo_all, 0) - pad, max(hi_all, 0) + pad * 4)
        ax.set_yticks(ys)
        ax.set_yticklabels([t[0] for t in items], color=INK, fontsize=9)
        ax.set_xlabel(f"difference ({unit}), bars = 95% CI", color=INK2)
    fig.suptitle(f"What each design decision is worth: ablation minus full system, {split} split (n={len(ids)})", color=INK, fontsize=12, x=0.5, y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return True

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    ap.add_argument("--results-dir", default=str(ROOT / "data/results"))
    ap.add_argument("--out-dir", default=str(ROOT / "docs"))
    ap.add_argument("--ref", default=MAIN, help="system the paired differences are computed for")
    args = ap.parse_args()
    runs = load_runs(Path(args.results_dir), args.split)
    if args.ref not in runs:
        print(f"no full {args.split} run of '{args.ref}' in {args.results_dir}")
        return 2
    runs, ids, partial = restrict_to_reference(runs, args.ref)
    if partial:
        print(f"NOTE: left out (they do not cover all {len(ids)} queries): "
              + ", ".join(f"{n} ({k}/{len(ids)})" for n, k in sorted(partial.items())))
    rows = summarise(runs, ids)
    lines = [f"# Results on the {args.split} split", "",
             "Cost is a token-based proxy, not money. Cached runs reuse the originally measured latency of every call; "
             "only `neuroroute_live` was run uncached in shuffled order and includes real model-swap time.", ""]
    lines += md_table(rows, len(ids))
    if partial:
        lines += ["", "Left out because they do not cover every query: " + ", ".join(f"{n} ({k}/{len(ids)})" for n, k in sorted(partial.items())) + "."]
    lines += ["", f"## Paired differences: {args.ref} minus each system (same queries)", ""] + paired_lines(runs, ids, args.ref)
    lines += ["", f"## Traffic of the routed system ({args.ref})", ""] + traffic_lines(runs[args.ref], ids)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    md = out_dir / f"RESULTS_{args.split}{'' if args.ref == MAIN else '_vs_' + args.ref}.md"   # another --ref must not overwrite the main report
    md.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    png = out_dir / "figs" / f"tradeoff_{args.split}.png"
    if args.ref == MAIN and plot(rows, png, args.split, len(ids)):
        abl = out_dir / "figs" / f"ablations_{args.split}.png"
        plot_ablations(runs, ids, abl, args.split)
        print(f"\nwrote {md}, {png} and {abl}")
    else:
        print(f"\nwrote {md}")
    return 0


if __name__ == "__main__":
    sys.exit(main())