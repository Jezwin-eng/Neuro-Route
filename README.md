# NeuroRoute

Self-optimizing AI inference: instead of sending every input through one fixed model, NeuroRoute designs a computational pathway per query (which model, whether to retrieve, whether to use a tool, whether to verify, how much budget, when to stop) and escalates automatically when its confidence is low.

Built for SpectoV National Hackathon (SNH '26), AI track. Solo entry. Runs fully locally (Ollama), tuned for a 6 GB GPU.

> **Status: work in progress.** Phase 0 (model client, cost/latency tracking, hardware-aware config, measurement) is done. Everything below the line "Roadmap" is planned, and this README will be rewritten with real results at the end.

## Architecture

```
Query
  -> Tier 1: fast gate (<5 ms, no LLM): embedding + classifier + risk rules + modality detection
       easy -> small model | high-risk -> full verified path | ambiguous -> Tier 2
  -> Tier 2: small-model planner -> schema-constrained JSON plan
  -> Deterministic compiler: validate plan, apply rules + budget caps, build graph
  -> Executor (sequential): run nodes, trace latency/tokens/cost
  -> Confidence check (fused signals vs calibrated threshold)
  -> Escalate (small -> medium -> large -> large + verifier) or terminate
```

Full design, hardware restrictions and the day-by-day plan: [docs/ROADMAP.md](docs/ROADMAP.md).

## What exists now (Phase 0)

- `neuroroute/clients/` - `ModelClient` (uniform `CallResult` with latency, tokens, cost proxy, confidence signals), Ollama backend, disk response cache, per-query tracker.
- `models.yaml` - model **slots** with hardware restrictions. Models can be swapped; `python -m neuroroute.clients.check_config` flags configurations that will not fit.
- `scripts/measure.py` - measures tokens/s per slot, verifies CPU/GPU residency, and measures the medium<->large swap penalty.

**Cost is a proxy**, not a bill: `(tokens_in*w_in + tokens_out*w_out) * model_size_weight`, plus measured reload time converted to the same unit (see `neuroroute/clients/cost.py`). Measured wall-clock latency is always reported alongside it.

## Setup (Arch Linux, NVIDIA GPU)

```bash
# Ollama with CUDA (check the exact package name: pacman -Ss ollama)
sudo pacman -S ollama-cuda
sudo systemctl enable --now ollama
nvidia-smi                      # confirm the driver

# models in models.yaml (verify the tags are current before pulling)
ollama pull qwen3:1.7b qwen3:4b qwen3:8b

python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

pytest                                      # unit tests (no Ollama needed)
python -m neuroroute.clients.check_config   # does the lineup fit the hardware?
python scripts/measure.py                   # writes measurements.json
```

## Layout

```
models.yaml            slots + hardware restrictions
neuroroute/
  clients/             ModelClient, Ollama backend, cache, tracker, config, hardware checks
  estimator/           Tier-1 gate, Tier-2 planner            (planned)
  planner/             graph compiler, fallback rules          (planned)
  executor/            graph runner, trace                     (planned)
  components/          retriever, tool, verifier, preprocess   (planned)
  confidence/          signals, fusion, calibration            (planned)
  eval/                datasets, baselines, scorer, plots      (planned)
app/                   Streamlit demo                          (planned)
prompts/               planner / verifier prompts
scripts/               measurement and eval entry points
tests/
docs/ROADMAP.md
```

## Roadmap

- [x] Phase 0: client, cost/latency tracking, config + hardware checks, measurement script
- [ ] Phase 1: eval set (dev/test split) and fixed baselines (small, medium, large, full)
- [ ] Phase 2: retriever, tool, verifier, modality preprocessor
- [ ] Phase 3: tiered complexity estimator
- [ ] Phase 4: graph compiler and executor
- [ ] Phase 5: confidence fusion and escalation
- [ ] Phase 6: evaluation, ablations, plots
- [ ] Phase 7: Streamlit demo and final write-up

## License

MIT
