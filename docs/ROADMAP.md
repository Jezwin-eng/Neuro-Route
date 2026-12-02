# NeuroRoute: Complete Build Roadmap and Plan

Self-optimizing AI inference architecture. Solo entry, about 4 days alongside classes, fully local, Python.

---

## 1. Goal and success criteria

Build a system that designs its own computational pathway for every input, instead of running one fixed model.

| Required output | How this project demonstrates it |
|---|---|
| At least 3 computational components | Small LLM, medium LLM, large LLM, retriever, tool, verifier (6) |
| Dynamic routing | Tiered estimator + planner produce a different graph per query |
| Confidence estimation | Fused score from retrieval similarity, self-consistency, verifier agreement, logprobs (if available) |
| Cost/latency tracking | Every node call logs wall-clock latency, tokens, and a cost proxy |
| Automatic escalation | Escalation ladder triggered by low confidence, bounded by budget |
| Measurable improvement over a fixed pipeline | Cost-vs-accuracy comparison against fixed baselines on a held-out test set |

The two criteria that are hardest to fake are the last two, so the baselines and the eval set are built first.

---

## 2. Architecture

```
Query
  |
  +-- Tier 1: fast gate (<5 ms, no LLM): embedding + classifier + deterministic risk rules + modality detection
  |      +-- clearly easy       -> small model directly
  |      +-- clearly high-risk  -> full verified pathway directly (safety floor)
  |      +-- ambiguous middle   -> Tier 2
  |
  +-- Tier 2: small-model planner -> schema-constrained JSON plan
  |
Deterministic compiler: validates plan against allowed nodes, applies budget caps, builds graph
  |
Executor (sequential): runs nodes, logs trace, enforces budget
  |
Confidence check: fused score vs calibrated threshold
  |
Escalate (upgrade tier / add retrieval / add verification)  OR  Terminate (return answer)
```

### Why tiered and not planner-only
- A planner LLM call on every query is expensive on this hardware: the CPU `small` slot generates about 43 tok/s (measured), so even a ~60-token JSON plan costs about 2 s including prompt processing. (An earlier estimate of 100-300 ms was wrong.) That exceeds the savings on trivial queries, so Tier 1 must resolve most queries and the plan schema must stay very compact.
- Small models tend to underestimate difficulty. Under-routing (hard query sent down the cheap path) is the costly error.
- Free-form plans are fragile. A schema plus a deterministic compiler means a bad plan cannot crash the executor.
- The planner does not have to be right. The confidence/escalation loop is the safety net for its mistakes.

### Plan schema (planner output)

```json
{
  "task_type": "factual_lookup | math | analysis | advice | chitchat | other",
  "risk": "low | medium | high",
  "needs_retrieval": true,
  "needs_tool": "calculator | none",
  "modality": "text",
  "output_requirements": {
    "format": "short answer | list | explanation",
    "needs_citation": true,
    "needs_verification": true
  },
  "budget_hint": "low | medium | high"
}
```

`output_requirements` drives downstream behaviour (add a verifier, force citations, check format).

### Compiler rules (deterministic, override the planner)
- `risk == high` always adds the verifier node.
- `needs_tool != none` adds the tool node before the answering model.
- `needs_retrieval` adds the retriever node before the answering model.
- Budget caps (max cost proxy, max latency, max steps) are applied last and cannot be exceeded.
- Invalid or unparsable plan: fall back to a rule-based plan. Never fail the query.

### Escalation ladder
`small -> medium -> large -> large + verifier`, with retrieval/tool added where the plan or failure reason suggests it.

Stop reasons (log one per query):
1. Confidence passed the threshold.
2. Budget exhausted.
3. Max steps reached.
4. Top of ladder reached.

### Confidence fusion
Signals: retrieval top-k similarity, self-consistency across N samples, verifier agreement, token logprobs (only if the runtime exposes them).
Fusion: logistic regression (or a simple weighted average) fit on the **dev split**. Threshold chosen on dev for a target accuracy. Never tune on the test split.

**Self-consistency policy:** sampling is an escalation-time signal, not a default. Run it only when the fused score of the cheaper signals lands inside a borderline band around the threshold, cap N at 3, and use it only for short-answer tasks where answers can be compared by normalized exact match (math, factual). On the CPU `small` slot each sample is a full generation, so N samples multiply latency by roughly N.

### Modality handling (real but lightweight)
The challenge asks whether vision/audio processing is required, so the system makes that decision for real, without adding multimodal models that cannot share 6 GB with the LLMs.
- Tier 1 detects modality deterministically from the attachment (MIME type / extension). Text-only input skips this entirely.
- The compiler routes non-text input to a **preprocessor node** placed before the answering model:
  - image -> OCR (Tesseract); output is extracted text
  - audio -> ASR (tiny/base Whisper-class model on CPU); output is a transcript
- If a preprocessor is not built or fails, the node returns an explicit `unsupported_modality` result, logs the reason, and the system degrades gracefully. It never fabricates an answer from an input it could not read.
- README scope statement: this is text extraction, not visual reasoning (no captioning, no VQA).
- Keep 3-5 multimodal demo inputs and report them separately. They are not part of the accuracy table, because the eval set is text-only.

### Verification design
Reusing the `large` weights as the verifier saves VRAM, but it is a weaker check than an independent model, because a model tends to share its own blind spots. So verification is layered, most independent first:
1. **Deterministic checks** (independent of any LLM): recompute with the calculator/Python tool for math, and check that cited claims are supported by the retrieved passages.
2. **Verifier pass**: a separate call with a separate prompt, grounded in retrieved evidence. Default: same weights as `large`. Optional: a different model in the `verifier` slot if it fits the swap budget.
3. **Measure it**: on the dev set, report the catch rate (wrong answers the verifier flags) and the false-alarm rate (correct answers it flags). If it does not beat a no-verifier run, say so.

In the README and demo UI, describe the verifier as a separate role and pass, not a separate checkpoint, unless a different model is configured. The requirement of at least 3 distinct models is met by the small, medium, and large weights regardless.

### Cost proxy (no cloud bill)
```
cost = (tokens_in * w_in + tokens_out * w_out) * model_size_weight  +  swap_penalty
```
- `model_size_weight` is roughly the model's parameter count in billions.
- `swap_penalty` is the measured reload time when a GPU model has to be swapped.
- Always report measured wall-clock latency alongside the proxy, and state in the write-up that cost is a proxy.

---

## 3. Model slots and hardware restrictions

Models are **not hard-wired**. The system is built around *slots*, each with constraints. Any model that satisfies a slot's constraints can be dropped in via `models.yaml`.

### 3.1 Development machine

| Item | Spec |
|---|---|
| OS | Arch Linux |
| CPU | AMD Ryzen 7000 series |
| GPU | NVIDIA RTX 3050, 6 GB VRAM |
| RAM | 16 GB |

### 3.2 Hard restrictions

**GPU (6 GB VRAM)**
- Usable budget is about 5.0-5.3 GB for weights + KV cache. Leave roughly 0.5-1 GB for the display, driver, and CUDA overhead (check actual free VRAM with `nvidia-smi`).
- Rough fit rule for Q4 quantization: weights in GB is about `params (B) x 0.55-0.6`. So about 4B = 2.5-3 GB, about 8B = 4.7-5 GB, about 14B = 8-9 GB (does **not** fit; do not use).
- Only **one** heavy GPU model (>~3 GB) can be resident at a time. Two small models can co-reside only if their combined weights + KV stay under the budget.
- Cap context at about 4096 tokens for the largest GPU model so the KV cache fits.

**CPU / RAM (16 GB)**
- Keep OS + Python + CPU-resident models + embeddings + vector index under about 10 GB, so there is page-cache room for model files (this shortens reloads).
- The CPU-resident slot should be a model of about 2B parameters or smaller at Q4 so that token speed stays usable.

**Throughput / eval**
- Cap output at about 150-300 tokens per answer in the eval set.
- Cache every baseline output keyed by (model id, prompt hash, params). Never rerun a baseline unless the model changes.

### 3.3 Slot definitions

| Slot | Role | Device | Constraints |
|---|---|---|---|
| `small` | Tier-2 planner + easy answers | CPU, always resident | <= ~2B Q4, about 1-1.5 GB RAM, must produce valid schema JSON reliably |
| `medium` | Moderate queries | GPU | <= ~4B Q4, about 2.5-3 GB |
| `large` | Hard queries | GPU (one heavy model at a time) | <= ~8B Q4, about 5 GB, ctx <= 4k |
| `verifier` | Checks answers on risky queries | default: same weights as `large` (different prompt); may be a different model if it fits | no extra VRAM by default |
| `embedder` | Retriever + Tier-1 gate | CPU | MiniLM-class, < 0.5 GB |
| `tool` | Calculator / sandboxed Python | CPU | no model |

### 3.4 Starting lineup (examples only, verify what is current before pulling)

| Slot | Example |
|---|---|
| `small` | Qwen3-1.7B class |
| `medium` | Qwen3-4B class |
| `large` / `verifier` | Qwen3-8B class |
| `embedder` | all-MiniLM-L6-v2 class |

### 3.5 Checklist for swapping in a new model

Run this every time a model is changed:

1. **Fit:** weights + KV at the target context stay within the slot's memory limit (verify in `nvidia-smi` / `htop`).
2. **Speed:** measure tokens/sec on this machine. Record it in `models.yaml`.
3. **Planner reliability** (for `small` only): at least ~95% valid schema JSON across the dev prompts, with constrained/JSON-mode decoding if available.
4. **Real tier gap:** the model must show a measurable accuracy gap over the next tier down on the dev set. If two tiers perform the same, routing has nothing to gain.
5. **Format availability:** a GGUF or Ollama build exists for it.
6. **Invalidate and redo:** baseline cache for that slot, `model_size_weight`, confidence calibration, and the escalation threshold. These all depend on the model.
7. Re-run the Tier-1 classifier training only if the tier roles changed (not if just the weights changed within a slot).

### 3.6 `models.yaml` template

```yaml
slots:
  small:
    name: <ollama-model-tag>
    device: cpu            # forced via num_gpu: 0
    ctx: 4096
    max_new_tokens: 256
    size_weight: 1.7       # approx params in billions
    keep_alive: -1         # stay resident
    measured_tok_s: null   # fill in during Phase 0
  medium:
    name: <ollama-model-tag>
    device: gpu
    ctx: 4096
    max_new_tokens: 256
    size_weight: 4
    keep_alive: 5m
    measured_tok_s: null
  large:
    name: <ollama-model-tag>
    device: gpu
    ctx: 4096
    max_new_tokens: 256
    size_weight: 8
    keep_alive: 5m
    measured_tok_s: null
  verifier:
    same_weights_as: large
    prompt: prompts/verifier.txt
  embedder:
    name: <sentence-transformers-model>
    device: cpu
runtime:
  swap_penalty_s: null     # measured medium<->large reload time
```

### 3.7 Consequences of the hardware

- **Medium <-> large swaps are a real cost.** Count `swap_penalty` in the cost proxy and report warm vs cold latency separately.
- **Run sequentially.** Parallel graph execution on one machine gives little gain and can slow everything down.
- **If swap overhead makes results messy**, fall back to two LLM tiers (small on CPU, large on GPU) and keep medium as a stretch.
- **Logprobs:** check whether your Ollama version exposes them. If not, use llama-cpp-python for the models that need them, or lean on self-consistency + verifier agreement + retrieval similarity.

### 3.8 Measured on the dev machine (Phase 0, Ollama 0.40.18, plugged in)

| Slot | Model | Device | tok/s | Median, ~128 tokens |
|---|---|---|---|---|
| small | qwen3:1.7b | CPU | 43 | 2.4 s |
| medium | qwen3:4b | GPU (100%) | 49 | 2.6 s |
| large | qwen3:8b | GPU (73%, partial CPU offload) | 19 | 4.7 s |

Medium <-> large swap: 2.9 s warm, 3.2 s first. Cold load of the 8B from disk: 5.7 s. Logprobs are exposed by this Ollama version.

Consequences:
- **Small and medium run at nearly the same speed.** Routing between them changes the cost proxy (compute) but barely changes wall-clock latency. Report both honestly. Wall-clock wins come from avoiding the large model and its swap.
- **Tier 2 is expensive (about 2 s).** See section 2. Most queries must be resolved by Tier 1.
- **Medium-tier gate (b), "swap under about half of a large-model answer":** 2.9 s against a 4.7 s answer of ~128 tokens is 0.62, but against a 256-token answer (about 13 s) it is about 0.22. Decide on the dev set's mean large-answer latency, with the rule as written.
- **Server settings are part of the experiment.** `OLLAMA_FLASH_ATTENTION` and `OLLAMA_KV_CACHE_TYPE` change outputs and speed but are not in the response-cache key. Fix them before caching baselines and record them with the results.
- **Measure and evaluate plugged in.** On battery the CPU was about 25-30% slower.

---

## 4. Phased roadmap (4 days)

Rough effort allocation. Classes will eat time, so each phase has a definition of done and a cut option.

### Daily checkpoints (hard cutoffs)

| Day | Must be true by end of day | If not, cut |
|---|---|---|
| 1 | Models run through `ModelClient`; swap penalty measured; eval set built and split; baselines (small, medium, large, full) cached on dev and test; medium-tier keep/drop decided | Shrink the eval set; drop the medium tier |
| 2 | All components work standalone; Tier-1 gate and Tier-2 planner produce validated plans; compiler and executor run the three example pathways end to end | Rules + classifier gate only |
| 3 morning | Confidence fusion and escalation ladder working; a mis-routed query escalates with a logged stop reason | Drop self-consistency |
| 3 afternoon | **Feature freeze.** Thresholds fixed on dev. Run the main test-split comparison once on the frozen system | Nothing new is added after this point |
| 4 | Ablations, plots, Streamlit UI, README, demo rehearsal from a clean start | Simplify the UI; keep plots and README |

### Phase 0: Setup and measurement (Day 1, a few hours)
- Install Ollama with CUDA support on Arch (check the exact package name with `pacman -Ss ollama`). Confirm the driver with `nvidia-smi`.
- Pull the three LLMs. Watch VRAM while the largest loads at 4k context.
- Force `small` onto the CPU (`num_gpu: 0` option) and time tokens/sec for every tier. Measure the medium<->large swap time.
- Create the repo skeleton and `models.yaml`.
- Write the `ModelClient` wrapper: every call returns
  `{output, latency_ms, tokens_in, tokens_out, cost_proxy, confidence_signals}`.

**Done when:** all models answer a test prompt through `ModelClient`, and `models.yaml` has measured speeds and the swap penalty.

### Phase 1: Benchmark and baselines (Day 1)
Do this before any routing logic.
- Build an eval set of about 90 queries in 4 buckets (20 easy and 20 high-risk hand-written, 25 GSM8K, 25 SQuAD; `scripts/build_eval_set.py`; scoring is deterministic: numeric match, whole-word containment, regex rubrics for high-risk):
  - easy (chitchat, simple facts)
  - moderate (needs retrieval over the local corpus)
  - reasoning/math (needs tool or large model)
  - high-risk (medical, legal, financial, ambiguous; about 20 hand-written)
- Label each with a ground-truth answer or a rubric. Prefer pre-labeled public datasets for most items; hand-write only the ~20 high-risk prompts.
- The separate bucket-labeled query set for training the Tier-1 classifier (no answers needed) is assembled at the start of Phase 3, from the unused GSM8K/SQuAD questions plus extra hand-written easy and high-risk prompts, so the small dev split is not the only training data.
- **Split into dev (calibration) and test (final report).** Never tune on test.
- Implement fixed baselines: always-small, always-medium, always-large (closed-book) in Phase 1. Always-full (retrieval + large + verifier) needs the Phase 2 retriever and verifier, so it is added on Day 2. Always-medium is required, because the medium-tier decision depends on it.
- Write the scorer (accuracy, cost proxy, latency) and cache all baseline outputs.

**Done when:** baseline accuracy/cost/latency table exists on dev and test.

**Medium-tier gate (decide here, with the rule written before looking at test results):** keep `medium` only if (a) it shows a clear accuracy gap over `small` on dev and (b) the measured swap penalty is small relative to a large-model answer (starting rule of thumb: under about half of it). Otherwise run two LLM tiers (small on CPU, large on GPU).

### Phase 2: Components (Day 1-2)
- Retriever: chunk a small corpus, embed, store in FAISS/Chroma, return top-k with similarity scores.
- Tool: safe calculator or sandboxed Python executor.
- Verifier: prompt that takes (question, answer, evidence) and returns agree/disagree + score, plus the deterministic checks from the verification design.
- Modality preprocessor: OCR for images and, if time allows, ASR for audio, each returning extracted text.
- Unit-test each component alone. Log latency and cost for each.

**Done when:** each component works standalone and is logged through `ModelClient`/tracker.

### Phase 3: Tiered complexity estimator (Day 2)
- Tier 1: embedding + scikit-learn classifier trained on the separate bucket-labeled training set, plus deterministic risk-keyword rules. Output: `easy | ambiguous | high-risk`.
- Modality detection from attachment type, routed to the preprocessor node (or the logged `unsupported_modality` fallback).
- Tier 2: small-model planner producing the JSON plan above (constrained decoding if available).
- Report estimator accuracy against the bucket labels.

**Done when:** every query gets a validated plan, and invalid output falls back to rules.

### Phase 4: Graph compiler and executor (Day 2-3)
- Compiler: plan -> graph (nodes, edges, budget), with the deterministic override rules from section 2.
- Executor: sequential run, per-node trace (latency, tokens, cost, output), budget enforcement.
- Non-text input runs the preprocessor node first; its latency and cost are traced like any other node.

**Done when:** the three example pathways run end to end:
- Easy -> small model
- Moderate -> retrieve -> medium
- High-risk -> retrieve -> large -> verifier

### Phase 5: Confidence and escalation (Day 3)
- Compute each confidence signal and fuse them. Fit the fusion on dev only.
- Implement the escalation ladder and the four stop reasons. Log why every escalation or stop happened.
- Self-consistency only in the borderline band, N <= 3, short-answer tasks only (see the policy in section 2).

**Done when:** a deliberately mis-routed hard query escalates automatically and ends with a logged stop reason.

### Phase 6: Evaluation and ablations (Day 3-4)
- Run NeuroRoute vs all baselines on the **test** split, with the thresholds already frozen on dev.
- Report bootstrap confidence intervals and use paired per-query comparisons. A test split of roughly 40-50 queries is noisy, so claim only differences that survive.
- Router ablation: rules-only vs LLM-planner-only vs hybrid.
- Component ablation: no estimator, no escalation, no verifier (and, if time allows, same-weights vs different-weights verifier). Include the verifier catch rate and false-alarm rate.
- Oracle regret: for each query, find the cheapest pipeline that answers correctly, then report how far each router is from that.
- Produce: cost-vs-accuracy Pareto plot, latency by bucket, % of queries escalated, cost saved at equal accuracy, estimator accuracy.

**Done when:** a results table and plots exist, with an honest statement of where NeuroRoute does not win.

### Phase 7: Demo UI and submission (Day 4)
- Streamlit app: query input, estimated complexity, generated graph, live trace (latency/cost per node), confidence score, escalation events.
- Side-by-side panel: the same query through the fixed pipeline.
- README: architecture diagram, results table, hardware and model notes, limitations.
- 2-3 minute demo script: one easy, one moderate, one high-risk query (the three examples from the problem statement).

**Done when:** a clean run-through of the demo works from a fresh start.

---

## 5. Repo structure

```
neuroroute/                 (git repo root)
  models.yaml               slots + hardware restrictions
  measurements.json         written by scripts/measure.py (committed)
  neuroroute/               Python package
    clients/                ModelClient, Ollama backend, cache, tracker, config, hardware checks
    estimator/              tier1 gate, tier2 planner, schema
    planner/                compiler, fallback rules
    executor/               graph runner, trace
    components/             retriever, tool, verifier, modality preprocessors
    confidence/             signals, fusion, calibration
    eval/                   datasets, baselines, scorer, plots (cache in eval/cache/, gitignored)
  app/                      Streamlit demo
  prompts/                  planner.txt, verifier.txt
  scripts/                  measure.py and eval entry points
  tests/
  docs/ROADMAP.md           this file
  README.md  LICENSE  pyproject.toml  requirements.txt
```

Model changes: edit `models.yaml`, then run `python -m neuroroute.clients.check_config`. It estimates fit against the hardware block and flags stale measurements; the manual checklist in section 3.5 still applies.

---

## 6. Cut list (if behind schedule)

Drop in this order:
1. Audio preprocessing (ASR), then image preprocessing (OCR). Never cut the modality detector or the logged `unsupported_modality` fallback.
2. Tier-2 planner v2 refinements (keep a rules + classifier gate).
3. Medium tier (fall back to small + large).
4. Self-consistency sampling (keep verifier + retrieval similarity).

**Never cut:** the dev/test split, the fixed baselines, the escalation loop, and the results plots.

---

## 7. Risks

| Risk | Mitigation |
|---|---|
| Swap overhead hides routing gains | Measure and report `swap_penalty`; fall back to two LLM tiers |
| Small planner outputs invalid JSON | Constrained decoding, schema validation, rule-based fallback |
| Tiers show no real accuracy gap | Check the tier gap on dev before building on it (section 3.5, item 4) |
| Thresholds overfit to the eval set | Calibrate on dev, report on test only |
| Eval takes too long locally | Short outputs, cached baselines, small eval set |
| Hardware limits cap model quality | Be explicit in the write-up; claim relative gains, not absolute accuracy |
| Same-weights verifier shares the generator's blind spots | Layer deterministic checks first; measure catch and false-alarm rates; allow a different verifier model |
| Small eval set gives noisy comparisons | Bootstrap confidence intervals, paired per-query comparison, separate Tier-1 training data |
| Absolute latency misses the problem statement's example numbers (120 ms / 600 ms / 2.5 s) | Report relative speedups vs the fixed baselines on this hardware; state that the examples are illustrative |

---

## 8. Open decisions and current defaults

| Decision | Current default | Status |
|---|---|---|
| Models | Local only, per section 3 slots; may change later based on what is current | Provisional |
| Eval data | Public datasets (math, factual QA) + about 20 hand-written high-risk prompts, 80-100 total | Assumed |
| Vision/audio | Modality detector + lightweight OCR/ASR preprocessor node (text extraction only) + logged unsupported-modality fallback | Assumed |
| Number of LLM tiers | Three (small/medium/large); the end-of-Phase-1 gate decides whether to drop to two | Assumed |
| Runtime | Ollama (switch to llama-cpp-python if logprobs are needed) | Assumed |
| UI | Streamlit | Assumed |

---

## 9. Final checklist

- [ ] `models.yaml` has measured speeds and swap penalty
- [ ] Baselines cached, dev/test split fixed
- [ ] At least 3 components working (small, large, retriever, tool, verifier all running)
- [ ] Dynamic routing produces different graphs for easy / moderate / high-risk
- [ ] Confidence score logged per query
- [ ] Cost and latency tracked per node and per query
- [ ] Escalation fires automatically and logs a stop reason
- [ ] Non-text input is detected and routed (or logged as unsupported), never silently ignored
- [ ] Test-split comparison vs fixed baselines with plots
- [ ] Ablations and oracle regret reported
- [ ] Verifier catch rate / false-alarm rate and confidence intervals reported
- [ ] Demo runs from a clean start
- [ ] README states cost is a proxy and lists limitations
