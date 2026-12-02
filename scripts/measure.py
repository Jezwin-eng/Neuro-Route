"""Phase 0 measurement: tokens/s per slot, CPU/GPU residency, medium<->large swap time.

    python scripts/measure.py                # full run
    python scripts/measure.py --runs 5 --swaps 4

Writes measurements.json (keyed by model name, so changing a model in models.yaml
marks old numbers stale). Needs `ollama serve` running with the models pulled.
Run it with nothing else using the GPU, and note the numbers are for THIS machine.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from neuroroute.clients import ModelClient, OllamaBackend, BackendError, Tracker, load_config  # noqa: E402
from neuroroute.clients.config import DEFAULT_MEASUREMENTS  # noqa: E402

PROMPT = "Explain in about 100 words how a hash table handles collisions."
MEASURE_TOKENS = 128


def has_model(available: list[str], name: str) -> bool:
    return name in available or (":" not in name and f"{name}:latest" in available)


def residency(backend: OllamaBackend, model: str) -> dict | None:
    for m in backend.ps():
        if m.get("name") == model or m.get("model") == model:
            size, vram = int(m.get("size", 0)), int(m.get("size_vram", 0))
            return {"size_bytes": size, "size_vram_bytes": vram,
                    "gpu_fraction": round(vram / size, 3) if size else None}
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--out", default=str(DEFAULT_MEASUREMENTS))
    ap.add_argument("--runs", type=int, default=3, help="timed generations per slot")
    ap.add_argument("--swaps", type=int, default=3, help="medium<->large round trips")
    args = ap.parse_args()

    cfg = load_config(args.config) if args.config else load_config()
    backend = OllamaBackend(cfg.runtime.ollama_url, cfg.runtime.request_timeout_s)
    client = ModelClient(cfg, backend, tracker=Tracker())

    try:
        available = backend.list_models()
        version = backend.version()
    except BackendError as e:
        print(f"ERROR: {e}")
        return 2

    owners = {n: s for n, s in cfg.slots.items() if not s.same_weights_as}
    missing = [s.name for s in owners.values() if not has_model(available, s.name)]
    if missing:
        print("Missing models. Pull them first:")
        for m in dict.fromkeys(missing):
            print(f"  ollama pull {m}")
        return 2

    result: dict = {
        "measured_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "ollama_version": version,
        "prompt": PROMPT,
        "max_new_tokens": MEASURE_TOKENS,
        "models": {},
    }

    print(f"Ollama {version}. Measuring {len(owners)} slots ({args.runs} timed runs each)\n")
    for slot, s in owners.items():
        first = client.generate(slot, PROMPT, max_new_tokens=MEASURE_TOKENS)
        runs = [client.generate(slot, PROMPT, max_new_tokens=MEASURE_TOKENS) for _ in range(args.runs)]
        rates = [r.tok_per_s for r in runs if r.tok_per_s]
        res = residency(backend, s.name)
        entry = {
            "slot": slot,
            "device": s.device,
            "tok_per_s": round(statistics.median(rates), 2) if rates else None,
            "latency_ms": round(statistics.median(r.latency_ms for r in runs), 1),
            "tokens_out": round(statistics.median(r.tokens_out for r in runs)),
            "first_call_load_ms": round(first.load_ms, 1),
            "residency": res,
        }
        result["models"][s.name] = entry
        note = ""
        if res and res["gpu_fraction"] is not None:
            if s.device == "cpu" and res["gpu_fraction"] > 0:
                note = "  <-- WARNING: expected CPU-only but part is on the GPU"
            if s.device == "gpu" and res["gpu_fraction"] < 0.99:
                note = f"  <-- WARNING: only {res['gpu_fraction']:.0%} on GPU (partial CPU offload, will be slow)"
        print(f"{slot:9s} {s.name:20s} {s.device:3s}  {entry['tok_per_s']} tok/s  "
              f"median {entry['latency_ms']} ms  first-load {entry['first_call_load_ms']} ms{note}")

    # medium <-> large swap (natural eviction: what the router will actually trigger)
    med, lar = cfg.slots.get("medium"), cfg.slots.get("large")
    if med and lar and not med.same_weights_as and not lar.same_weights_as and med.name != lar.name:
        loads: list[float] = []
        for _ in range(args.swaps):
            for slot in ("medium", "large"):
                r = client.generate(slot, "Say OK.", max_new_tokens=4)
                loads.append(r.load_ms)
        # the first round may include disk reads; later rounds reflect a warm page cache
        warm = loads[2:] if len(loads) > 2 else loads
        result["swap"] = {
            "pair": [med.name, lar.name],
            "cold_s": round(loads[0] / 1000, 3),
            "mean_s": round(statistics.mean(warm) / 1000, 3),
            "loads_ms": [round(x, 1) for x in loads],
            "n": len(loads),
        }
        print(f"\nswap {med.name} <-> {lar.name}: first {result['swap']['cold_s']} s, "
              f"warm mean {result['swap']['mean_s']} s  (loads_ms={result['swap']['loads_ms']})")
        if result["swap"]["mean_s"] < 0.05:
            print("  note: ~0 s means the models stayed co-resident; check the residency warnings above.")

    # logprobs probe
    probe_client = ModelClient(cfg, backend, tracker=Tracker(), want_logprobs=True)
    probe = probe_client.generate("small", "Say OK.", max_new_tokens=4)
    result["logprobs_supported"] = probe.confidence_signals.mean_logprob is not None
    print(f"\nlogprobs exposed by this Ollama version: {result['logprobs_supported']}")

    Path(args.out).write_text(json.dumps(result, indent=2) + "\n")
    print(f"\nWrote {args.out}. Next: python -m neuroroute.clients.check_config")
    return 0


if __name__ == "__main__":
    sys.exit(main())
