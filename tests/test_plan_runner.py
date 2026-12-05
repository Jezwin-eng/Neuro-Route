"""Multimodal planning: registry, plan validation, scheduling, rule planner, graph runner (fake tools, no models)."""
from pathlib import Path

import pytest

from neuroroute.clients.tracker import Tracker
from neuroroute.multimodal.graph import Node, Plan, PlanError, check, estimate_ms, plan_from_dict, prune_unused, schedule
from neuroroute.multimodal.registry import default_registry
from neuroroute.multimodal.rules import FileFact, Refusal, rule_plan
from neuroroute.multimodal.runner import GraphRunner, Tool, ToolContext, ToolError, ToolResult, Value

R = default_registry()
FILES = {"f1": "image", "f2": "audio", "f3": "document", "f4": "video", "f5": "text"}


def P(nodes, outputs=None, **kw):
    return Plan([Node(*n) if len(n) == 4 else Node(n[0], n[1], n[2], {}) for n in nodes],
                outputs or [nodes[-1][0]], **kw)


def errs(plan, files=FILES, **kw):
    clean, e = check(plan, R, files, **kw)
    assert (clean is None) == bool(e)
    return e


# ---- registry / structure -----------------------------------------------------------------------------------------
def test_registry_describes_every_tool_and_timings_replace_estimates():
    assert len(R.describe()) == len(R.names()) == 14 and "speak(text) -> audio" in " ".join(R.describe())
    R2 = R.with_timings({"speak": 123})
    assert R2["speak"].est_ms == 123 and R["speak"].est_ms != 123 and R2["transcribe"].est_ms == R["transcribe"].est_ms


def test_plan_from_dict_accepts_both_output_spellings_and_rejects_junk():
    d = {"nodes": [{"id": "n1", "tool": "transcribe", "inputs": ["file:f2"]}], "output": "n1", "budget_ms": 5000}
    p = plan_from_dict(d)
    assert p.outputs == ["n1"] and p.budget_ms == 5000.0 and p.source == "llm"
    for bad in (None, {}, {"nodes": []}, {"nodes": [{"id": 1, "tool": "x"}], "outputs": ["a"]},
                {"nodes": [{"id": "a", "tool": "x", "inputs": "f1"}], "outputs": ["a"]},
                {"nodes": [{"id": "a", "tool": "x"}]}, {"nodes": [{"id": "a", "tool": "x"}], "outputs": []}):
        with pytest.raises(PlanError):
            plan_from_dict(bad)


# ---- validation ---------------------------------------------------------------------------------------------------------
def test_valid_plan_is_normalised_params_coerced_and_defaults_filled():
    p = P([("n1", "extract_document", ["file:f3"], {}), ("n2", "speak", ["n1"], {"speed": "1.5"}),
           ("n3", "enhance_image", ["file:f1"], {"scale": "4"})], ["n2", "n3"])
    clean, e = check(p, R, FILES)
    assert not e
    assert clean.node("n2").params == {"voice": "female", "speed": 1.5} and clean.node("n3").params == {"scale": 4}
    assert clean.node("n1").params == {"max_chars": 20000}


@pytest.mark.parametrize("node,frag", [
    (("n1", "make_coffee", [], {}), "unknown tool"),
    (("n1", "enhance_image", ["file:f1"], {"colour": "red"}), "unknown parameter"),
    (("n1", "edit_image", ["file:f1"], {}), "missing required parameter 'instruction'"),
    (("n1", "speak", ["file:f5"], {"voice": "robot"}), "must be one of"),
    (("n1", "enhance_image", ["file:f1"], {"scale": 9}), "between"),
    (("n1", "enhance_image", ["file:f1"], {"scale": 2.5}), "whole number"),
    (("n1", "speak", ["file:f1"], {}), "must be text"),
    (("n1", "transcribe", ["file:f1"], {}), "must be audio"),
    (("n1", "edit_image", ["file:f9"], {"instruction": "x"}), "no uploaded file 'f9'"),
    (("n1", "speak", ["file:f5", "file:f5"], {}), "takes 1 input"),
    (("n1", "combine", [], {}), "at least 1"),
    (("n1", "describe_image", ["nowhere"], {}), "neither an uploaded file nor a node"),
])
def test_validation_catches_each_kind_of_bad_node(node, frag):
    assert any(frag in e for e in errs(P([node])))


def test_graph_level_errors():
    assert any("duplicate" in e for e in errs(P([("n1", "transcribe", ["file:f2"]), ("n1", "transcribe", ["file:f2"])])))
    assert any("bad node id" in e for e in errs(P([("1x", "transcribe", ["file:f2"])])))
    assert any("not a node" in e for e in errs(P([("n1", "transcribe", ["file:f2"])], ["zzz"])))
    cyc = P([("a", "combine", ["b"]), ("b", "combine", ["a"])])
    assert any("cycle" in e for e in errs(cyc))
    many = P([(f"n{i}", "transcribe", ["file:f2"]) for i in range(5)], ["n0"])
    assert any("too many nodes" in e for e in errs(many, max_nodes=3))


def test_budget_check_uses_registry_estimates():
    p = P([("n1", "edit_image", ["file:f1"], {"instruction": "add a hat"})])
    assert estimate_ms(p, R) == R["edit_image"].est_ms
    assert any("exceeds the budget" in e for e in errs(p, budget_ms=10_000))
    assert not errs(p, budget_ms=120_000)
    p.budget_ms = 10_000
    assert any("exceeds the budget" in e for e in errs(p))


def test_unused_nodes_are_pruned_and_noted():
    p = P([("n1", "transcribe", ["file:f2"]), ("n2", "extract_document", ["file:f3"])], ["n1"])
    clean, e = check(p, R, FILES)
    assert not e and [n.id for n in clean.nodes] == ["n1"] and "dropped unused nodes: n2" in clean.notes
    assert [n.id for n in prune_unused(P([("a", "transcribe", ["file:f2"]), ("b", "combine", ["a"])], ["b"])).nodes] == ["a", "b"]


# ---- scheduling ------------------------------------------------------------------------------------------------------
def test_schedule_groups_nodes_that_share_a_model():
    p = P([("a", "describe_image", ["file:f1"]), ("b", "transcribe", ["file:f2"]), ("c", "describe_image", ["file:f1"]),
           ("d", "answer_text", ["a", "b", "c"], {"question": "q"})])
    assert [n.id for n in schedule(p, R)] == ["a", "c", "b", "d"]          # both VLM calls back to back


def test_schedule_respects_dependencies_over_grouping():
    p = P([("a", "describe_image", ["file:f1"]), ("b", "combine", ["a"]), ("c", "describe_image", ["file:f1"])], ["b", "c"])
    order = [n.id for n in schedule(p, R)]
    assert order.index("a") < order.index("b") and order == ["a", "c", "b"]


# ---- rule planner -----------------------------------------------------------------------------------------------------
def F(*kinds):
    return [FileFact(f"f{i + 1}", k) for i, k in enumerate(kinds)]


def tools(plan):
    return [n.tool for n in plan.nodes]


CASES = [
    ("Say Hello world in a girl voice", [], ["literal_text", "speak"], {"text": "Hello world"}, "female"),
    ('Read it out in a man\'s voice: "good morning"', [], ["literal_text", "speak"], {"text": "good morning"}, "male"),
    ("enhance the image and give the guy a hat", ["image"], ["edit_image", "enhance_image"], {"instruction": "give the guy a hat"}, None),
    ("make it sharper", ["image"], ["enhance_image"], None, None),
    ("give the man a hat", ["image"], ["edit_image"], {"instruction": "give the man a hat"}, None),
    ("what does this audio say", ["audio"], ["transcribe"], None, None),
    ("", ["audio"], ["transcribe"], None, None),
    ("What are the action items?", ["audio"], ["transcribe", "answer_text"], None, None),
    ("what is in this picture?", ["image"], ["describe_image"], {"question": "what is in this picture?"}, None),
    ("give me a summary of the image", ["image"], ["describe_image"], None, None),
    ("", ["document"], ["extract_document", "answer_text"], None, None),
    ("read this aloud", ["document"], ["extract_document", "speak"], None, "female"),
    ("What is 17 times 23?", [], ["answer_text"], {"question": "What is 17 times 23?"}, None),
    ("Summarise these", ["document", "document"], ["extract_document", "extract_document", "answer_text"], None, None),
    ("Compare them", ["image", "audio", "document"], ["describe_image", "transcribe", "extract_document", "answer_text"], None, None),
    ("", ["video"], ["extract_audio", "transcribe", "video_contact_sheet", "describe_image", "combine"], None, None),
]


@pytest.mark.parametrize("req,kinds,want_tools,param,voice", CASES)
def test_rule_planner_cases_and_every_plan_validates(req, kinds, want_tools, param, voice):
    files = F(*kinds)
    plan = rule_plan(req, files, R)
    assert not isinstance(plan, Refusal), plan
    assert tools(plan) == want_tools and plan.source == "rules" and plan.notes
    if param:
        assert any(all(n.params.get(k) == v for k, v in param.items()) for n in plan.nodes)
    if voice:
        assert plan.node(plan.outputs[0]).params["voice"] == voice
    clean, e = check(plan, R, {f.id: f.kind for f in files})
    assert not e, e


def test_multi_image_enhance_gives_one_output_per_image_and_ignores_other_files():
    plan = rule_plan("upscale these", F("image", "image", "document"), R)
    assert tools(plan) == ["enhance_image", "enhance_image"] and len(plan.outputs) == 2
    assert any("ignored non-image files" in n for n in plan.notes)


@pytest.mark.parametrize("req,kinds,frag", [
    ("create a video of a dog", [], "cannot generate video"),
    ("compose a song about rain", [], "cannot generate music"),
    ("clone my voice and say hi", [], "cannot clone"),
    ("draw a cat", [], "cannot generate an image"),
    ("enhance this", [], "needs an image"),
    ("give him a hat", ["audio"], "answer"),            # no image: edit is not triggered; this becomes a question
    ("", [], "Type a question"),
    ("say", [], "What should I say"),
])
def test_refusals_and_non_edits(req, kinds, frag):
    plan = rule_plan(req, F(*kinds), R)
    if frag == "answer":
        assert not isinstance(plan, Refusal) and tools(plan) == ["transcribe", "answer_text"]
    else:
        assert isinstance(plan, Refusal) and frag in plan.reason and plan.supported


# ---- runner ------------------------------------------------------------------------------------------------------------
def ok(text="out", lat=100.0, vtype="text", **kw):
    return ToolResult(Value(vtype, text=text), latency_ms=lat, model="fake", **kw)


def runner(impls, reg=R, max_esc=1, tracker=None):
    return GraphRunner(reg, {n: Tool(reg[n], *(i if isinstance(i, tuple) else (i, None))) for n, i in impls.items()},
                       tracker or Tracker(), max_esc)


def ctx(tmp_path):
    return ToolContext(tmp_path)


SPEAK_PLAN = P([("n1", "literal_text", [], {"text": "hello"}), ("n2", "speak", ["n1"], {"voice": "female", "speed": 1.0})])


def test_runs_in_order_passes_values_along_and_traces_every_call(tmp_path):
    seen = {}

    def speak(c, ins, params, variant):
        seen["in"], seen["params"], seen["variant"] = ins[0].text, params, variant
        return ok("clip.wav", 400, "audio")
    r = runner({"literal_text": lambda c, i, p, v: ok(p["text"], 1), "speak": speak})
    res = r.run(SPEAK_PLAN, {}, ctx(tmp_path))
    assert res.ok and res.stop_reason == "plan_complete" and res.outputs[0].type == "audio"
    assert seen == {"in": "hello", "params": {"voice": "female", "speed": 1.0}, "variant": "default"}
    assert [n.slot for n in res.trace.nodes] == ["literal_text", "speak"] and res.latency_ms == 401
    assert [x["status"] for x in res.rows()] == ["passed", "passed"] and res.rows()[1]["why it stopped"] == "no_verifier"
    assert res.gpu_ms == 0


def test_file_inputs_reach_the_tool_and_gpu_time_is_counted(tmp_path):
    img = Value("image", path=tmp_path / "a.png")
    got = {}

    def enhance(c, ins, p, v):
        got["v"] = ins[0]
        return ok("big.png", 900, "image")
    plan = P([("n1", "enhance_image", ["file:f1"], {"scale": 2})])
    res = runner({"enhance_image": enhance}).run(plan, {"f1": img}, ctx(tmp_path))
    assert got["v"] is img and res.gpu_ms == 900


def test_verifier_failure_escalates_to_the_next_variant(tmp_path):
    seen, scores = [], iter([0.3, 0.9])

    def speak(c, ins, p, v):
        seen.append(v)
        return ok(f"clip-{v}", 500, "audio")
    r = runner({"literal_text": lambda c, i, p, v: ok("hi", 1), "speak": (speak, lambda c, i, p, out: next(scores))})
    res = r.run(SPEAK_PLAN, {}, ctx(tmp_path))
    n2 = res.nodes[1]
    assert seen == ["default", "alternate"] and n2.variant == "alternate" and n2.score == 0.9
    assert n2.stop_reason == "confidence_passed" and n2.status == "passed" and len(n2.attempts) == 2
    assert res.outputs[0].text == "clip-alternate"
    assert [n.slot for n in res.trace.nodes] == ["literal_text", "speak", "speak:verify", "speak", "speak:verify"]   # every attempt and check is traced


def test_ladder_exhausted_keeps_the_best_attempt_and_flags_it(tmp_path):
    scores = iter([0.2, 0.5])
    r = runner({"literal_text": lambda c, i, p, v: ok("hi", 1),
                "speak": (lambda c, i, p, v: ok(f"clip-{v}", 100, "audio"), lambda *a: next(scores))})
    res = r.run(SPEAK_PLAN, {}, ctx(tmp_path))
    n2 = res.nodes[1]
    assert n2.status == "low_confidence" and n2.stop_reason == "top_of_ladder" and res.ok
    assert res.outputs[0].text == "clip-alternate"                       # the 0.5 attempt beat the 0.2 attempt


def test_best_attempt_wins_even_if_the_later_one_is_worse(tmp_path):
    scores = iter([0.6, 0.1])
    r = runner({"literal_text": lambda c, i, p, v: ok("hi", 1),
                "speak": (lambda c, i, p, v: ok(f"clip-{v}", 100, "audio"), lambda *a: next(scores))})
    assert r.run(SPEAK_PLAN, {}, ctx(tmp_path)).outputs[0].text == "clip-default"


def test_max_escalations_zero_stops_after_one_attempt(tmp_path):
    r = runner({"literal_text": lambda c, i, p, v: ok("hi", 1),
                "speak": (lambda c, i, p, v: ok("clip", 100, "audio"), lambda *a: 0.1)}, max_esc=0)
    n2 = r.run(SPEAK_PLAN, {}, ctx(tmp_path)).nodes[1]
    assert len(n2.attempts) == 1 and n2.stop_reason == "max_escalations" and n2.status == "low_confidence"


def test_a_tool_error_on_one_variant_falls_through_to_the_next(tmp_path):
    def speak(c, ins, p, v):
        if v == "default":
            raise ToolError("voice model missing")
        return ok("clip", 100, "audio")
    res = runner({"literal_text": lambda c, i, p, v: ok("hi", 1), "speak": speak}).run(SPEAK_PLAN, {}, ctx(tmp_path))
    assert res.ok and res.nodes[1].attempts[0]["error"] == "voice model missing" and res.nodes[1].variant == "alternate"


@pytest.mark.parametrize("boom", [ToolError("nope"), ValueError("kaput")])
def test_failed_node_skips_downstream_and_the_job_reports_it(tmp_path, boom):
    def bad(c, i, p, v):
        raise boom
    r = runner({"literal_text": bad, "speak": lambda c, i, p, v: ok("clip", 1, "audio")})
    res = r.run(SPEAK_PLAN, {}, ctx(tmp_path))
    assert not res.ok and res.stop_reason == "node_failed" and res.outputs == []
    assert (res.nodes[0].status, res.nodes[1].status, res.nodes[1].stop_reason) == ("failed", "skipped", "upstream_failed")
    assert str(boom) in res.nodes[0].error


def test_uninstalled_tool_is_a_failed_node_not_a_crash(tmp_path):
    res = runner({"literal_text": lambda c, i, p, v: ok("hi", 1)}).run(SPEAK_PLAN, {}, ctx(tmp_path))
    assert not res.ok and "not installed" in res.nodes[1].error


def test_verifier_crash_keeps_output_flags_it_and_does_not_retry(tmp_path):
    def boom(*a):
        raise RuntimeError("whisper not loaded")
    r = runner({"literal_text": lambda c, i, p, v: ok("hi", 1), "speak": (lambda c, i, p, v: ok("clip", 1, "audio"), boom)})
    n2 = r.run(SPEAK_PLAN, {}, ctx(tmp_path)).nodes[1]
    assert n2.status == "low_confidence" and n2.stop_reason == "verifier_error" and len(n2.attempts) == 1
    assert "whisper not loaded" in n2.attempts[0]["verifier_error"]


def test_budget_stops_the_plan_and_marks_the_rest_skipped(tmp_path):
    plan = P([("n1", "transcribe", ["file:f2"]), ("n2", "answer_text", ["n1"], {"question": "q"}),
              ("n3", "combine", ["n2"])])
    r = runner({"transcribe": lambda c, i, p, v: ok("t", 5000), "answer_text": lambda c, i, p, v: ok("a", 5000),
                "combine": lambda c, i, p, v: ok("c", 5000)})
    res = r.run(plan, {"f2": Value("audio", path=tmp_path / "x.wav")}, ctx(tmp_path), budget_ms=6000)
    assert res.stop_reason == "budget_exhausted" and not res.ok
    assert [n.status for n in res.nodes] == ["passed", "passed", "skipped"] and res.nodes[2].stop_reason == "budget_exhausted"


def test_budget_blocks_a_retry_that_would_not_fit(tmp_path):
    r2 = R.with_timings({"speak": 4000})
    r = runner({"literal_text": lambda c, i, p, v: ok("hi", 1),
                "speak": (lambda c, i, p, v: ok("clip", 5000, "audio"), lambda *a: 0.1)}, reg=r2)
    n2 = r.run(SPEAK_PLAN, {}, ctx(tmp_path), budget_ms=8000).nodes[1]
    assert len(n2.attempts) == 1 and n2.stop_reason == "budget_exhausted" and n2.status == "low_confidence"


def test_nodes_run_grouped_by_model_and_trace_is_written_to_disk(tmp_path):
    plan = P([("a", "describe_image", ["file:f1"]), ("b", "transcribe", ["file:f2"]), ("c", "describe_image", ["file:f1"]),
              ("d", "answer_text", ["a", "b", "c"], {"question": "q"})])
    r = runner({k: (lambda c, i, p, v: ok("x", 10)) for k in ("describe_image", "transcribe", "answer_text")},
               tracker=Tracker(tmp_path / "runs"))
    files = {"f1": Value("image", path=tmp_path / "i.png"), "f2": Value("audio", path=tmp_path / "a.wav")}
    res = r.run(plan, files, ctx(tmp_path), job_id="j1")
    assert [n.slot for n in res.trace.nodes] == ["describe_image", "describe_image", "transcribe", "answer_text"]
    line = (tmp_path / "runs" / "multimodal.jsonl").read_text().strip()
    assert '"query_id": "j1"' in line and '"n_nodes": 4' in line


# ---- how to speak: what can be done becomes an effect, the rest is reported, never read out and never silently dropped ----------
@pytest.mark.parametrize("req,text,voice,effects,unsupported", [
    ("say how are you but as a monkey", "how are you", "female", ["monkey"], None),
    ("Say How are you but as a monkey.", "How are you", "female", ["monkey"], None),
    ('say "good morning" like a pirate', "good morning", "female", [], "pirate"),
    ("say hello in a pirate voice", "hello", "female", [], "pirate"),
    ("say hello in a deep robot voice", "hello", "female", ["deep", "robot"], None),
    ("say hello like a robot", "hello", "female", ["robot"], None),
    ('say "hello there" like a chipmunk', "hello there", "female", ["chipmunk"], None),
    ("say hello in a monster voice", "hello", "female", ["monster"], None),
    ("say hello in a deep man's voice", "hello", "male", [], None),          # a man's voice is already deep: no extra effect
    ("say hello like a girl", "hello", "female", [], None),
    ("say hello as a man", "hello", "male", [], None),
    ("say hello in a man's voice", "hello", "male", [], None),
    ('say "hello" in a girl voice', "hello", "female", [], None),
    ("say hello world", "hello world", "female", [], None),
    ("say I am happy", "I am happy", "female", [], None),
    ("say hello in a slow voice", "hello", "female", ["slow"], None),
])
def test_speech_style_is_split_from_the_words(req, text, voice, effects, unsupported):
    plan = rule_plan(req, [], R)
    assert not isinstance(plan, Refusal)
    assert plan.node("n1").params["text"] == text and plan.node("n2").params["voice"] == voice
    fx = [n for n in plan.nodes if n.tool == "audio_effect"]
    assert [n.params["effect"] for n in fx] == effects
    assert plan.outputs == [(fx[-1] if fx else plan.node("n2")).id]
    if unsupported:
        assert len(plan.caveats) == 1 and f'"{unsupported}"' in plan.caveats[0] and text in plan.caveats[0]
    elif "monkey" in effects:
        assert len(plan.caveats) == 1 and "approximation" in plan.caveats[0]
    else:
        assert plan.caveats == []


def test_effects_on_an_uploaded_audio_clip():
    plan = rule_plan("make this sound like a robot", F("audio"), R)
    assert [n.tool for n in plan.nodes] == ["audio_effect"] and plan.node("n1").inputs == ["file:f1"] and plan.caveats == []
    two = rule_plan("make these deeper and add echo", F("audio", "audio"), R)
    assert [(n.inputs, n.params["effect"]) for n in two.nodes] == [(["file:f1"], "deep"), (["n1"], "echo"), (["file:f2"], "deep"), (["n3"], "echo")]
    assert two.outputs == ["n2", "n4"]
    assert [n.tool for n in rule_plan("transcribe this", F("audio"), R).nodes] == ["transcribe"]
    assert "audio_effect" not in [n.tool for n in rule_plan("what does this say, is it fast?", F("audio"), R).nodes]
    for p in (plan, two):
        assert check(p, R, {"f1": "audio", "f2": "audio"})[1] == []


def test_caveats_survive_validation_and_reach_the_outcome(tmp_path):
    from neuroroute.multimodal.graph import check
    plan = rule_plan("say hello like a pirate", [], R)
    clean, errs = check(plan, R, {})
    assert errs == [] and clean.caveats == plan.caveats and len(clean.caveats) == 1
    from test_pipeline import system
    from neuroroute.multimodal.pipeline import run_request
    out = run_request(system(), "say hello like a pirate", [], tmp_path)
    assert out.ok and out.caveats == clean.caveats and "not everything" in out.message
    assert out.job.outputs and out.plan.node("n1").params["text"] == "hello"
    plain = run_request(system(), 'say "hello" in a girl voice', [], tmp_path)
    assert plain.message == "Done." and plain.caveats == []


def test_a_silent_video_is_not_sent_to_the_transcriber():
    from neuroroute.multimodal.rules import FileFact
    plan = rule_plan("what happens?", [FileFact("f1", "video", "a.mp4", has_audio=False)], R)
    assert tools(plan) == ["video_contact_sheet", "describe_image", "answer_text"]
    loud = rule_plan("what happens?", [FileFact("f1", "video", "a.mp4")], R)
    assert "transcribe" in tools(loud)


@pytest.mark.parametrize("req", ["say hello in Morgan Freeman's voice", "say hi in Taylor Swift\u2019s voice", "say it in the voice of Morgan Freeman", "clone this voice"])
def test_imitating_a_named_person_is_refused(req):
    assert isinstance(rule_plan(req, [], R), Refusal)


@pytest.mark.parametrize("req", ["say hello in a girl voice", "Say hello in My voice", "say hello in the voice of a robot"])
def test_ordinary_voice_requests_are_not_mistaken_for_cloning(req):
    assert not isinstance(rule_plan(req, [], R), Refusal)


def test_a_recording_can_be_transcribed_and_read_back_in_another_voice():
    from neuroroute.multimodal.rules import FileFact
    plan = rule_plan("write down what is said in this recording, then read it back in a man's voice", [FileFact("f1", "audio", "s.wav")], R)
    assert tools(plan) == ["transcribe", "speak"] and plan.outputs == ["n1", "n2"] and plan.node("n2").params["voice"] == "male"
    only = rule_plan("read this back in a man's voice", [FileFact("f1", "audio", "s.wav")], R)
    assert tools(only)[:2] == ["transcribe", "speak"] and only.outputs == [only.nodes[-1].id]
    assert tools(rule_plan("transcribe this", [FileFact("f1", "audio", "s.wav")], R)) == ["transcribe"]


# ---- drawing a new picture --------------------------------------------------------------------------------------------------------
from neuroroute.multimodal.rules import NO_IMAGEGEN, image_prompt  # noqa: E402


@pytest.mark.parametrize("req,prompt", [("create an image of two monkeys", "two monkeys"), ("draw a cat", "a cat"),
                                        ("CREATE A IMAGE WITH 2 MONKEYS IN IT", "2 MONKEYS"), ("make me a picture of a red bicycle on a hill.", "a red bicycle on a hill"),
                                        ("Please generate an illustration showing a castle at dawn", "a castle at dawn")])
def test_the_drawing_prompt_is_the_thing_to_draw(req, prompt):
    assert image_prompt(req) == prompt


def test_a_new_picture_is_planned_only_when_image_generation_is_installed():
    plan = rule_plan("create an image of two monkeys", [], R, {"generate_image"})
    assert tools(plan) == ["generate_image"] and plan.node("n1").params == {"prompt": "two monkeys"} and not plan.node("n1").inputs
    for avail in (None, set()):
        r = rule_plan("create an image of two monkeys", [], R, avail)
        assert isinstance(r, Refusal) and r.reason == NO_IMAGEGEN and "fetch_models.py --image" in r.reason
    with_image = rule_plan("draw a cat", [FileFact("f1", "image", "a.png")], R, {"generate_image"})
    assert "generate_image" not in tools(with_image)                                          # an uploaded image is edited or described, not replaced