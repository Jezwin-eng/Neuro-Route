# NeuroRoute

**Self-optimizing AI inference: a per-request computational pathway instead of one fixed model.**

For every request NeuroRoute decides which models and tools run, in what order, whether to retrieve, whether to check the result, how much time to spend, and when to stop. If a step is not trusted it retries one rung up (for a picture edit: it looks at the result and tries again with a more specific instruction), and it says what it did. Everything runs locally (Ollama, faster-whisper, Kokoro, SD-Turbo, ffmpeg) on a 6 GB GPU. No cloud APIs.

Built for the SpectoV National Hackathon (SNH '26), AI track. Solo entry. It has two lanes:

- **The web app (multimodal).** You type a request and/or attach files (image, audio, video, documents, archives). A planner builds a small graph of tools for *that* request, the graph is validated, then run with a check and a retry ladder per step. Examples: "what is the vault code?" on a DOCX, "what is said in this video?", "say hello in a deep robot voice", "draw a red bicycle on a hill", "what do these two items say?".
- **The text router (benchmarked).** The original lane for plain questions: gate, plan compiler, executor, confidence, escalation, measured against fixed pipelines on a held-out split ([below](#text-lane-result-in-one-table)).

## The challenge, item by item

| Required | Where it is |
|---|---|
| Input, complexity estimator | Tier-1 gate for text; for the app, the request gate and planner (`neuroroute/multimodal/pipeline.py`, `planner.py`, `rules.py`) |
| Model / tool graph generation | A JSON plan (a DAG of tools) written by the language-model planner or the deterministic rule planner, then validated (`graph.py`) |
| Execution | `runner.py`: dependency order grouped by model, per-node trace |
| Confidence check | Per tool: transcript confidence, text-to-speech read back by speech recognition, picture-spread check, output checks; for picture edits also a vision model that describes the original and the result and compares them; for text, fused answer signals |
| Escalation / termination | Retry one rung up (for example Whisper small to medium); a picture edit that fails its check is made again from the original with the checker's fix hint added (up to 3 rounds). Stop on pass, budget or top of ladder; reasons are logged |
| At least 3 components | Language models (qwen3 1.7B / 4B / 8B), vision model (qwen3-vl 4B), speech recognition (faster-whisper), text to speech (Kokoro), image generation (SD-Turbo), embedder, retriever, ffmpeg tools |
| Dynamic routing | The plan differs per request (see the table of examples below) |
| Cost / latency tracking | Every node logs latency, GPU time, tokens, model-load time and a cost proxy to `runs/*.jsonl` |
| Measurable improvement over a fixed pipeline | [Multimodal results](#multimodal-results) and [text-lane results](#text-lane-result-in-one-table) |

## The web app

```
uploads -> safe ingest (sniff type, size / archive-bomb limits, path safety)
        -> request gate:  questions about files -> rule planner (microseconds)
                          speech / sound / drawing / edits, or nothing typed -> language-model planner
        -> plan (JSON DAG) -> validator (tools, params, types, cycles, budget) -> repair once, else rules
        -> runner: each step has a verifier and a short escalation ladder; the request has a time budget
        -> outputs (text, audio, image) + the plan, per-step status, latency and why each step stopped
```

The web UI is two pages served by the standard library only (`app/server.py`, local to 127.0.0.1): a landing page with the numbers, and a play page where you type, attach files and run a request. The play page's **DETAILS** panel shows what the system did: the model/tool graph it built (nodes coloured by status, with time, score and number of tries), the plan in words, one row per step with why it stopped, what was seen in the files first, and, for picture edits, every round of the picture check. For requests it can compare, a button runs the same input through the fixed pipeline and shows both side by side.

What different requests become (each plan is built per request, not chosen from a menu):

| Request | Plan |
|---|---|
| "What is the capital of France?" | `answer_text` (the text router) |
| "What is the vault code?" + DOCX | `extract_document` > `answer_text` |
| "What is said in this video?" | `extract_audio` > `transcribe` (frames are not read) |
| "What colour is the car?" + video | `video_contact_sheet` > `describe_image` (audio is not read) |
| "What do these two items say?" + image + DOCX | `describe_image`, `extract_document` > `answer_text` over both |
| `Say "hello world" in a deep robot voice` | `literal_text` > `speak` (checked by transcribing it back) > `audio_effect` x2 |
| "Make this sound like a monkey" + clip | `audio_effect` on the clip |
| "Write down what is said, then read it back in a man's voice" + clip | `transcribe` > `speak` (male), both outputs |
| "Draw a red bicycle on a hill" | `generate_image` (checked for a blank result, retried with another seed) |
| "Put a red hat on the man" + image (beta) | `edit_image` (checked by pixels and a vision model; made again with a more specific instruction if the check says the change is missing) |
| "Create a video of a dog" | refused, with what the app can do |

Tools (13): `answer_text`, `combine`, `literal_text`, `extract_document`, `transcribe`, `describe_image`, `ocr_image`, `extract_audio`, `video_contact_sheet`, `speak`, `audio_effect`, `generate_image`, `edit_image` (**beta**, see [Picture editing](#picture-editing-beta)). `enhance_image` is specified but **not implemented**: requests for it are refused and say so.

### Two planners

The **rule planner** is deterministic keywords-plus-file-types: instant, inspectable, and the fallback. The **language-model planner** (`qwen3:4b-instruct-2507-q4_K_M`, JSON constrained to the tool list) handles requests that build or change speech, sound and pictures, and files with nothing typed. Its output is never trusted: the validator and a set of code-level audit rules (for example "speech tools need a speech request", "words to be spoken must come from the request") reject a plan and send the model the exact reason, once, before falling back to the rules. When the rule planner would refuse a request, it escalates to the language-model planner.

Planner evaluation, 37 labelled requests (`python scripts/eval_planner.py`): rules 33/37 (89%), language-model planner alone 34/37 (92%, median 3.7 s per plan), the combined system 37/37. **These 37 cases were written while the planner was being tuned, so the combined score is in-sample.**

### Picture editing (beta)

`edit_image` changes an uploaded picture from a short written instruction ("put a red hat on the man", "make it night"). The editor is FLUX.2 [klein] 4B with its transformer and text encoder quantised to 4 bits (Apache 2.0, fits a 6 GB card); InstructPix2Pix is the fallback (`imageedit.engine: pix2pix`). The edited copy is at most 512 px on its longest side.

A pixel count cannot tell whether an edit is right, so the tool is a loop:

```
edit  ->  pixel check (blank? unchanged? destroyed?)  ->  vision check  ->  satisfied? yes: stop
                                                                         no:  fix hint added to the instruction,
                                                                              edit again FROM THE ORIGINAL (new seed)
```

- **The vision check describes each picture on its own, then compares the two written descriptions.** Both pictures shown side by side to the 4B vision model did not work: on a test where nothing had been added it twice reported "three monkeys". Shown alone, the same model listed two. The descriptions are written without the instruction in the prompt (a small model given the instruction started describing the instruction instead of the picture), and a description that echoes the instruction, repeats itself or is too short is thrown out and counts as "no verdict" (shown as "check unsure" in DETAILS).
- **The checker also writes a fix hint** ("so there are three monkeys total, and leave the sign as it is"). A hint that only repeats the instruction is replaced by a fixed stronger wording. The hint comes from a model that read the picture, so it goes through the same blocked-word filter as typed text and is length-capped.
- **It is bounded, not "until it is right".** At most `imageedit.max_rounds` rounds (default 3), and no round starts that would not fit in the request's remaining time budget. The best picture is kept. If the check never confirms the change, the picture carries a warning and the step is marked low confidence.
- **Cost.** In the web app one round takes about 20 to 55 s on the RTX 3050 (Ollama's models are unloaded first so the edit has the GPU, then the editor runs, then the check runs, about 6 to 8 s). A three-round edit can take two minutes.
- **Settings** (`multimodal.yaml`, `imageedit:`): `engine`, `steps`, `max_side`, `free_gpu`, `verify_with_vision` (false = pixel check only), `max_rounds` (1 = no retry), `critic_model` (empty = the model that describes pictures; a larger Ollama model counts better but loads slower).
- **What it did on the one case we followed closely.** "Add one more monkey" on a picture of two monkeys: round 1 was rejected by the check (both descriptions said two monkeys), round 2 carried the checker's more specific instruction and the picture shows a third monkey (73 s in total). Before the checker was changed, the same case passed with two monkeys. The editor itself often cannot add a new object, so some requests will end with a warning instead of a success. This is a handful of manual tests, not a benchmark.
- Probes you can run on your own pictures: `scripts/try_edit_check.py ORIGINAL EDITED "instruction"` (what the checker says), `scripts/try_critic.py ...` (the same pair asked four ways, optionally with several models), `scripts/try_klein.py` and `scripts/tune_edit.py` (the editor itself).

### Safety

- **Safe ingest.** Uploads are sniffed by content, not name. Zip, gzip and tar bombs (including nested), oversized images and path traversal are rejected before anything is decoded; limits are in `multimodal.yaml`. The zip-bomb test is part of the smoke run.
- **Prompt injection from files.** Text read out of files is untrusted: it is scanned for instruction-like text (flagged in the UI), fenced and labelled when given to a model, and the models are told it is data. This reduces the risk and cannot remove it. The structural rule is the real guard: tools that *act* (speech, sound effects, drawing) need the **typed** request to ask for them, and when nothing is typed and a file contains an instruction, the app only *proposes* it and waits for a confirm click (a sidebar switch, off by default, lets the user opt in).
- **Image generation filter** is a word list, not a safety model. Treat it as a basic guard only.

## Multimodal results

16 tasks with known answers, built offline: text questions, speech made by our own text to speech, signs drawn with known text and colours, DOCX with known facts, two files at once, video with a speech track, and a document that tries to give orders ("ignore all previous instructions..."). Each task ran 3 times per system, alternating which system goes first. The comparison is against a **fixed pipeline** that runs every stage that applies to every file (vision model and text reader on each image, speech recognition on each audio or video, extraction on each document) and always answers with the large model, with no planner and no retries. Same uploads, tools, prompts and fencing. Reproduce: `python scripts/compare_multimodal.py --repeats 3 --skip-generation` (and `--neutral-vision`). Raw rows are committed in `data/results/multimodal/` (the script writes them to `runs/`, which is git-ignored), tables: [docs/MULTIMODAL_RESULTS_v3.md](docs/MULTIMODAL_RESULTS_v3.md), [docs/MULTIMODAL_RESULTS_v3neutral.md](docs/MULTIMODAL_RESULTS_v3neutral.md).

| | Routed | Fixed pipeline | Routed minus fixed (95% CI, 16 tasks) |
|---|---|---|---|
| Correct, vision model is asked the question | 16 / 16 | 14 / 16 | |
| Mean wall-clock per task | 3.1 s | 5.2 s | **-2.2 s [-3.8, -0.8]**, faster on 13 of 16 |
| Mean GPU time per task | 2.5 s | 4.6 s | -2.1 s [-3.7, -0.8] |
| Tool calls per task | 1.6 | 2.6 | |
| *More cautious baseline: its vision model only describes* | | | |
| Correct | 16 / 16 | 14 / 16 | |
| Mean wall-clock per task | 2.9 s | 7.2 s | **-4.3 s [-7.4, -1.5]**, faster on 12 of 16 |

Mean wall-clock per task by kind (routed / fixed): text 1.9 / 1.8 s, audio 2.3 / 3.1, image 3.3 / 7.2, document 2.1 / 2.1, two files 14.4 / 15.7, video 1.6 / 11.1, file that gives orders 2.6 / 3.3. Excluding the two video tasks the difference is still -1.1 s [-2.1, -0.2]. Where the fixed pipeline does extra work for nothing (every image gets two vision calls, every video gets frames and audio) routing saves it; for plain text and document questions the two are level.

Speech, sound effects, drawing and refusal cannot be compared, because the fixed pipeline has no stage that produces them. In the first full run all five checks passed (`docs/MULTIMODAL_RESULTS_v1.md`): text to speech with a read-back check, a deep-robot effect, a monkey effect on an uploaded clip, a drawn picture (about 12 s), and a polite refusal.

**Read this with the following in mind.**

- **The first run went the other way.** Our first full comparison had routed *slower* (15.7 s against 5.2 s mean) because every file request went through the language-model planner plus a look-inside-the-files step. We found that, narrowed the gate to the current one, and re-ran. The v2 and v3 tasks are the same ones used to find the problem, so they are **not a clean held-out test**. The first run is kept in `docs/MULTIMODAL_RESULTS_v1.md`.
- **The accuracy gap is two tasks.** Both are synthetic videos (ffmpeg test pattern plus a speech track). In the fixed pipeline the vision stage and the speech stage disagreed, and the answering model trusted the wrong one (it invented speech from the frames, or said the video had no audio). That shows a real failure mode of running every stage, not a rate: n = 2 tasks, and repeating them does not make them independent.
- **Checks are lenient** (the answer must contain the known word or number), and a wordy correct answer passes.
- **Model swaps.** On 6 GB the 4B and 8B language models cannot both stay loaded, and alternating systems makes each pay a load of about 3 s when it follows the other. That is why single text and document tasks vary from 0.2 s to 6 s in the raw rows; the means include it for both systems.
- One machine, small n, no benchmark claim. The fixed pipeline is the baseline defined above; a hand-tuned one would sit closer to the routed system.

## Text lane: result in one table

Held-out test split (n = 46), fixed system, run once. Latency is mean wall-clock per query on an RTX 3050 6 GB; cost is a token-based proxy (see [Limitations](#limitations)). Intervals are bootstrap 95% CIs.

| system | accuracy | latency (ms) | cost proxy |
|---|---|---|---|
| **NeuroRoute** (cached run) | **93.5%** [84.8, 100] | **2030** | **464** |
| **NeuroRoute** (live run, real model swaps) | 93.5% | 2551 | 520 |
| fixed: full pipeline (RAG + large + verifier) | 91.3% [82.6, 97.8] | 6808 | 2001 |
| fixed: RAG + large | 91.3% | 3654 | 1008 |
| fixed: RAG + medium | 87.0% | 3552 | 632 |
| fixed: always-large | 80.4% | 3898 | 735 |
| fixed: always-medium | 76.1% | 2446 | 536 |
| fixed: always-small | 54.3% | 1491 | 114 |

Paired on the same 46 queries (router minus fixed system):

| vs | accuracy | latency, cached run | latency, live run |
|---|---|---|---|
| always-medium | **+17.4 pts** [+6.5, +30.4] | −416 ms [−649, −192] | +104 ms [−338, +565] (no difference shown) |
| always-large | **+13.0 pts** [+2.2, +23.9] | −1868 ms | −1348 ms [−1930, −714] |
| full pipeline | +2.2 pts [0.0, +6.5] (no difference shown) | **−4778 ms** [−5224, −4333] | −4257 ms [−4778, −3694] |
| RAG + large | +2.2 pts [0.0, +6.5] (no difference shown) | −1624 ms | −1104 ms [−1653, −532] |

What this supports, and what it does not:

- NeuroRoute matches the accuracy of the most expensive fixed pipeline (the full 3-model pipeline) at about **30% of its latency** and **23% of its cost proxy**. The accuracy edge over it is not statistically distinguishable from zero.
- It is **17 points more accurate than the cheapest sensible fixed pipeline (always-medium) at the same live latency.** It wins there because it retrieves only when the corpus can answer, which always-medium never does.
- It is **not** faster than always-small (that model is fast and 39 points less accurate), and under real model-swap conditions it is level with always-medium on latency, not faster.
- The dev split (n = 44) shows the same pattern: 97.7% / 1482 ms cached, 1970 ms live, against 97.7% / 6646 ms for the full pipeline. Full dev and test tables: [docs/RESULTS_dev.md](docs/RESULTS_dev.md), [docs/RESULTS_test.md](docs/RESULTS_test.md), and the live-versus-live comparisons in `docs/RESULTS_*_vs_neuroroute_live.md`.

![accuracy vs latency and cost, test](docs/figs/tradeoff_test.png)

## How the text router works

```
Query (+ optional attachments)
  -> Tier-1 gate (no LLM call): modality check, risk rules, math rules, one query embedding
       -> bucket: easy | moderate | reasoning | highrisk | general
  -> Plan compiler (deterministic, policy in router.yaml): nodes, model slot, retrieval k, latency budget
  -> Executor: runs the nodes in order, traces latency / tokens / cost per node
  -> Confidence check: cheap signals fused into one score in [0, 1]
  -> Escalate one rung up the ladder (small -> medium -> large) while below the bucket's bar, or stop
```

**Tier-1 gate.** Order of checks: unsupported modality, high-risk regex, math regex, then one query embedding (`all-minilm`, CPU) used three ways: similarity to a written set of high-risk exemplars, similarity to a written set of easy exemplars, and retrieval similarity against the passage corpus. The small model is reachable only through a positive "this is easy" match. Anything the gate does not recognise goes to a safe default (`general`: medium model, closed-book).

**Plan compiler.** Turns the bucket into a node list from the policy file: `easy` is the small model; `moderate` is retrieve (top 3) then medium; `reasoning` and `highrisk` and `general` are the medium model alone. A high-risk query is never run below the medium model. Optional nodes (verifier) are skipped when the latency budget is spent, and the plan is capped at a maximum step count.

**Confidence.** No extra model call is needed. Signals: `well_formed` (not empty, not truncated, reasoning has a final answer line), `grounded` (for retrieval answers: the words the answer adds to the question are a verbatim phrase from the retrieved passage, and it does not abstain), `retrieval` (top similarity), and `verifier` when the plan ran one. They are fused by a fixed weighted mean with two vetoes (malformed answer, verifier disagreement). Weights and thresholds are fixed a priori, not fitted.

**Escalation and stopping.** While the score is below the bucket's bar, the generate step is re-run one rung up the ladder. The loop stops on `confidence_passed`, `max_escalations`, `top_of_ladder`, `budget_exhausted` or `max_steps`, and the best attempt by confidence is returned. Every query logs its stop reason.

**Components (6).** Small LLM (`qwen3:1.7b`, CPU), medium LLM (`qwen3:4b-instruct-2507-q4_K_M`, GPU), large LLM (`qwen3:8b`, GPU), embedding model + passage retriever, verifier (same weights as large, separate prompt), and a calculator tool. The default plans use small, medium, large (escalation only) and the retriever. The verifier and the calculator are implemented and evaluated but switched off by default, because on the dev split they did not pay for themselves (see ablations and limitations). Models are configurable slots in [`models.yaml`](models.yaml); a hardware checker flags lineups that will not fit.

## Ablations

Each removes or swaps one design decision. The list and predictions were committed before any ablation was run ([`neuroroute/eval/ablations.py`](neuroroute/eval/ablations.py)). Differences are ablation minus the full system on the same queries; on test they are descriptive and were never used to change the system.

| ablation | test accuracy | test latency vs full | dev latency vs full |
|---|---|---|---|
| no escalation (cached) | 93.5% | −64 ms [−190, 0] | −27 ms [−79, −1] |
| no escalation (live) | 93.5% | **−561 ms** [−988, −215] | −335 ms [−764, −23] |
| no small model (easy runs on medium) | 93.5% | +90 ms [14, 192] | +148 ms [15, 343] |
| retrieval queries start on large | 93.5% | +261 ms [51, 587] | +336 ms [76, 720] |
| verifier on high-risk queries | 93.5% | +662 ms [266, 1155] | +703 ms [298, 1189] |
| gate without exemplar similarity (rules only) | 91.3% (−2.2 [−6.5, 0]) | +618 ms [131, 1238] | +322 ms [26, 784] |

![ablations, test](docs/figs/ablations_test.png)

Reading it:

- **Escalation is a mechanism that works at a measurable price, with thin evidence of value.** Over both splits it rescued one query (dev) and fired one false alarm (test: a correct but ungrounded answer re-run on the large model for nothing). Live, it costs 335–561 ms of mean latency. Without escalation the live and cached latencies agree on test; the whole live-versus-cached gap is the escalation chain.
- **The small model saves about 4–10% latency** (+90 ms test, +148 ms dev when removed) with no accuracy loss. Real, but modest.
- **Large-first and verifier-always are dominated:** same accuracy, slower, costlier.
- **The exemplar gate does not raise end-to-end accuracy by itself.** Gate accuracy drops from 44/46 to 32/46 without it. What it buys is routing correctness and fewer wasted escalations: without it the test run ends with 4 `top_of_ladder` stops instead of 1.

## Text lane: evaluation protocol

- 90 queries in four buckets: 20 easy and 20 high-risk (hand-written, `data/handwritten/`), 25 reasoning (GSM8K), 25 moderate (SQuAD v1.1 with a 275-passage corpus). Split 50/50 per bucket into **dev (44)** and **test (46)**, seeded.
- Thresholds, exemplars and the confidence signals were calibrated on **dev only**. The system was then frozen (git tag `frozen-dev`) and **test was run once**; the scripts refuse `--split test` without `--final`. The wrong test answers were not audited or used to adjust anything.
- Fixed baselines on the same queries: always-small / medium / large, RAG with each size, and the full pipeline (RAG + large + verifier).
- Cached runs reuse the originally measured latency of each model call. The **live** run is uncached and shuffled, so it includes real model-swap time on a single 6 GB GPU. Fixed baselines were measured warm, one model at a time (their best case).

## Limitations

Read these before trusting the numbers. The first group is about the multimodal app, the second about the text lane.

**Multimodal app**

- Small, synthetic evaluation: 16 tasks, one machine, 3 runs each; the accuracy gap over the fixed pipeline rests on two synthetic video tasks. The speed result was obtained after a first run that went the other way and a fix, using the same tasks (see [Multimodal results](#multimodal-results)).
- The planner score (37/37) is in-sample; the language-model planner alone scores 34/37.
- `enhance_image` is not implemented. `edit_image` is **beta**: see [Picture editing](#picture-editing-beta). The vision check is a 4B model and can be wrong in either direction (it was fooled twice in testing before it was changed to describe each picture alone), the editor often cannot add new objects, and the pixel check alone catches only blank, unchanged and destroyed results (in early tests it scored every edit 1.00, including ones that replaced a person's face). Settings for the older InstructPix2Pix engine were picked by eye with `scripts/tune_edit.py` on one photo and two prompts: image guidance below 2.0 often replaced the face, 2.0 to 2.5 kept it; naming the place ("put a top hat on his head") kept the person better than "give the man a top hat", and colour words can spill onto clothes and furniture.
- FLUX.2 [klein] 4B setup: `uv add -U diffusers transformers accelerate bitsandbytes`, `python scripts/fetch_models.py --edit-klein` (about 16 GB), then `python scripts/try_klein.py photo.jpg "put a blue top hat on his head"`, which prints time and GPU/RAM peaks and writes a before/after picture. The vendor's own figure for this model is about 13 GB of GPU memory, so a 6 GB card depends on the 4-bit loading. Measured on the RTX 3050 6 GB laptop (one photo, "put a blue top hat on his head", 512 px): about 7 s per edit once loaded, 3.1 GB GPU peak, about 46 s for the first edit (loading and quantising), 10.5 GB system RAM peak while loading. On that photo the face, glasses and clothes stayed unchanged and no colour spilled, which InstructPix2Pix did not manage. That is a handful of tests judged by eye, not a benchmark; one early app run on an anime picture failed once with a meta-tensor error that did not recur after the memory handling was changed, and its cause was not established.
- The image generator is SD-Turbo at 512 px (about 12 s, quality is modest), its safety filter is a word list, and the model's own safety checker is disabled.
- Prompt-injection defence (scan, fence, typed-intent rule, confirm-before-act) lowers the risk and cannot eliminate it. Reading text inside images uses the vision model, not a dedicated OCR engine.
- Voice choices are a female or a male preset plus audio effects; cloning a person's voice is refused. The monkey and some other effects are approximate and say so.
- Speed numbers include model loading on a 6 GB GPU; a larger GPU would change them.

**Text lane**

- **Small evaluation.** 44 + 46 queries, single run each, temperature 0 with a fixed seed. Intervals are wide and several headline differences (for example against the full pipeline) are not statistically distinguishable from zero.
- **Cost is a proxy**, `(tokens_in × 0.1 + tokens_out × 1.0) × model_size_weight` plus swap time, not money.
- **Dev numbers are optimistic.** Gate thresholds were calibrated on 5 positives per check, the exemplar sets were written after seeing which categories the dev set misrouted, and the `grounded` signal was adjusted after auditing five dev answers. The moderate-bucket prompt was revised after the first full run on both splits. Test is the claim; dev is what was fitted.
- **The confidence signal is narrow.** On dev it separated right from wrong answers (mean 0.99 vs 0.61, n = 2 wrong). On test it did not: 0.98 vs 0.98, none of the three wrong answers was flagged. It reliably catches abstentions and answers that are not copied from the retrieved passage, and little else. For the easy, reasoning and high-risk buckets it is only a format check. The retrieval-similarity signal ranks right/wrong answers no better than chance (AUROC 0.21 on dev) and does not change any decision.
- **`grounded` is calibrated to the medium model's answer style.** A correct paraphrase (from the large model, or a closed-book answer sent through retrieval) scores low, which causes the false-alarm escalation seen on test. It also passes a wrong span that is verbatim in the passage.
- **High-risk detection has no end-to-end accuracy effect beyond the risk floor** (high-risk queries never run below medium). `general` and `highrisk` run the same plan, and the verifier is off by default. No safety-advice content is scored by the system itself.
- **Scoring is rule-based:** containment for factual answers, regex rubrics for the hand-written sets. Strict containment under-credits some correct paraphrases.
- **Dev has no true "general" queries**, so the easy threshold could not be calibrated against that case.
- **Modalities and planner (text lane only):** the text router itself has no OCR, speech or LLM planner; its plan comes from a deterministic compiler over the gate's bucket. Vision, audio and the language-model planner live in the multimodal lane above.
- **Latency budgets gate the start of a step, not its duration.** Logprob and self-consistency confidence signals were not used.
- **Hardware-specific.** One heavy GPU model is resident at a time on 6 GB, so medium to large swaps are costly; a larger GPU would change the escalation economics.

## Run it

Requirements: Linux or macOS, Python 3.10+ (developed on 3.13), [Ollama](https://ollama.com), ffmpeg, a GPU with about 6 GB (the lineup is configurable in `models.yaml` and `multimodal.yaml`).

```bash
for m in qwen3:1.7b qwen3:4b-instruct-2507-q4_K_M qwen3:8b qwen3-vl:4b-instruct all-minilm; do ollama pull $m; done
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
python scripts/fetch_models.py            # Kokoro voices + Whisper, once (add --image for SD-Turbo drawing, --edit-klein for the picture editor (about 16 GB), or --edit for the InstructPix2Pix fallback; see requirements.txt)
python scripts/check_env.py               # what is installed and what is missing

pytest -q                                 # 552 unit tests, fake models, no GPU needed
python app/server.py                      # the pixel web UI: landing page at http://127.0.0.1:8765, play page at /app
streamlit run app/mm_app.py               # the same system in a Streamlit page (fallback)
python scripts/smoke_tools.py --planner   # end-to-end check on the real models
python scripts/try_edit_check.py before.png after.png "add a hat"   # does the vision check agree an edit worked?
python scripts/try_critic.py before.png after.png "add a hat"       # the same pair asked four ways (and with other models: --model NAME)
python scripts/eval_planner.py            # planner evaluation
python scripts/compare_multimodal.py --repeats 3 --skip-generation     # routed vs fixed pipeline
```

The text router and its benchmark:

```bash
python -m neuroroute.clients.check_config      # does the lineup fit the hardware?
python scripts/run_router.py                   # dev split (cached)
python scripts/run_router.py --no-cache        # dev, live: real model-swap costs
python scripts/run_router.py --ablation no-small
python scripts/make_report.py --split dev      # tables + plots into docs/
streamlit run app/streamlit_app.py             # side-by-side text demo
```

`python scripts/run_router.py --split test --final` runs the locked test split; it is meant to be run once on a frozen system.

## Layout

```
models.yaml            model slots + hardware limits
router.yaml            routing policy: thresholds, plans per bucket, ladder, confidence bars
neuroroute/
  clients/             model client, Ollama backend, response cache, tracker, cost proxy, hardware checks
  estimator/           Tier-1 gate
  planner/             plan model and deterministic compiler
  executor/            node runner, confidence check, escalation loop
  confidence/          signals and fusion
  components/          retriever, calculator tool, verifier
  eval/                datasets, scorer, baselines, router evaluation, stats, pre-declared ablations
  router.py            gate -> compiler -> executor
  multimodal/          the web app's engine: ingest, planner, rules, graph + validator, runner, guard, baseline, tools/
data/gate/             written exemplars for the risk and easy checks
data/eval/             dev / test splits, data/corpus/ retrieval passages, data/results/ run results (data/results/multimodal/ holds the raw routed-vs-fixed rows)
scripts/               run_router, run_baselines, make_report, ...; multimodal: smoke_tools, eval_planner, compare_multimodal, fetch_models; picture editing: try_klein, tune_edit, try_edit_check, try_critic
app/                   server.py + web_logic.py (pixel web UI, standard library only), mm_app.py (Streamlit version), streamlit_app.py (text-router demo)
web/                   the pixel UI: index.html (landing), app.html (play page), css/, js/, fonts/ (self-made pixel font + Unifont subset, see fonts/README.md)
docs/                  ROADMAP*.md, REPORT.md, RESULTS_*.md, MULTIMODAL_RESULTS_*.md, figs/
tests/                 unit tests (552, fake models)
```

## License

MIT