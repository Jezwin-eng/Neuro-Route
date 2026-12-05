"""The planner eval's own wiring: the labelled cases are consistent and the scoring says what it should."""
import importlib.util
import sys
from pathlib import Path

import pytest

from neuroroute.multimodal.graph import Node, Plan
from neuroroute.multimodal.planner import Planner
from neuroroute.multimodal.registry import default_registry
from test_planner import SPEAK_HELLO_SIR, ScriptedLLM

spec = importlib.util.spec_from_file_location("eval_planner", Path(__file__).resolve().parents[1] / "scripts" / "eval_planner.py")
ev = importlib.util.module_from_spec(spec)
sys.modules["eval_planner"] = ev
spec.loader.exec_module(ev)
R = default_registry()
AVAILABLE = set(R.names()) - {"enhance_image", "edit_image"}


def test_labelled_cases_are_consistent():
    ids = [c.id for c in ev.CASES]
    assert len(ids) == len(set(ids)) >= 30
    for c in ev.CASES:
        assert c.action in ("plan", "cannot", "ask"), c.id
        if c.action == "plan":
            assert c.tools and set(c.tools) <= set(R.names()) and set(c.final) <= set(c.tools), c.id
            assert all(set(a) <= set(R.names()) for a in c.alt) and set(c.params) <= set(c.tools), c.id
        else:
            assert not c.tools, c.id
        for f in c.files:
            assert f.kind in ("image", "audio", "video", "document", "text"), c.id
    assert sum(1 for c in ev.CASES if c.action == "cannot") >= 5 and any(not c.request for c in ev.CASES)
    for c in ev.CASES:                                                 # optional-tool cases name a real tool, and never both ways at once
        assert not (c.requires and c.unless) and all(t in R.names() for t in (c.requires, c.unless) if t), c.id


def plan_of(*pairs, outputs=None, caveats=()):
    nodes = [Node(f"n{i}", t, ins, p) for i, (t, ins, p) in enumerate(pairs, 1)]
    return Plan(nodes, outputs or [nodes[-1].id], caveats=list(caveats))


def test_scoring_checks_action_tools_final_params_and_caveats():
    c = next(c for c in ev.CASES if c.id == "speak-plain")
    good = plan_of(("literal_text", [], {"text": "Hello world"}), ("speak", ["n1"], {"voice": "female"}))
    assert ev.score(c, ev.Got("plan", good)) == (True, "")
    assert not ev.score(c, ev.Got("cannot"))[0]
    assert "tools" in ev.score(c, ev.Got("plan", plan_of(("answer_text", [], {"question": "x"}))))[1]
    male = plan_of(("literal_text", [], {"text": "hello world"}), ("speak", ["n1"], {"voice": "male"}))
    assert "speak.voice" in ev.score(c, ev.Got("plan", male))[1]
    wrong_text = plan_of(("literal_text", [], {"text": "bye"}), ("speak", ["n1"], {"voice": "female"}))
    assert "literal_text.text" in ev.score(c, ev.Got("plan", wrong_text))[1]
    pirate = next(c for c in ev.CASES if c.id == "speak-pirate-unsupported-style")
    p = plan_of(("literal_text", [], {"text": "hello there"}), ("speak", ["n1"], {}))
    assert "cannot be done" in ev.score(pirate, ev.Got("plan", p))[1]
    p.caveats = ["pirate: not possible"]
    assert ev.score(pirate, ev.Got("plan", p))[0]
    wrong_final = plan_of(("literal_text", [], {"text": "hello world"}), ("speak", ["n1"], {"voice": "female"}), outputs=["n1"])
    assert "final" in ev.score(c, ev.Got("plan", wrong_final))[1]
    refuse = next(c for c in ev.CASES if c.id == "cannot-generate-image")
    assert ev.score(refuse, ev.Got("cannot"))[0] and not ev.score(refuse, ev.Got("plan", good))[0]


def test_alternative_tool_sets_are_accepted():
    c = next(c for c in ev.CASES if c.id == "video-summary")
    base = [("extract_audio", ["file:f1"], {}), ("transcribe", ["n1"], {}), ("video_contact_sheet", ["file:f1"], {}),
            ("describe_image", ["n3"], {}), ("combine", ["n2", "n4"], {})]
    assert ev.score(c, ev.Got("plan", plan_of(*base)))[0]
    assert ev.score(c, ev.Got("plan", plan_of(*base, ("answer_text", ["n5"], {"question": "q"}))))[0]
    assert not ev.score(c, ev.Got("plan", plan_of(*base[:2])))[0]


def test_rules_baseline_runs_and_is_reported():
    res = ev.run_eval(R, None, ev.CASES, use_llm=False, available=AVAILABLE | {"answer_text", "combine"})
    assert res["cases"] == len(ev.CASES) == len(res["rows"]) and res["rules_correct"] == sum(r["rules_ok"] for r in res["rows"])
    missed = {r["id"] for r in res["rows"] if not r["rules_ok"]}
    assert {"files-image-asks-for-image", "ask-vague", "speak-echo", "speak-the-document"} <= missed   # what rules cannot do
    assert {"speak-plain", "plain-question", "effect-on-clip", "files-image-says-speak", "speak-clone-voice", "silent-video", "transcribe-then-speak"} & missed == set()


def test_llm_side_mirrors_the_pipeline_and_is_scored():
    cases = [c for c in ev.CASES if c.id in ("files-image-says-speak", "files-image-asks-for-image", "ask-vague")]
    llm = ScriptedLLM(SPEAK_HELLO_SIR,
                      {"understanding": "wants an image", "action": "cannot", "cannot_do": ["no image generation"]},
                      {"understanding": "vague", "action": "plan", "outputs": ["n1"],
                       "nodes": [{"id": "n1", "tool": "answer_text", "inputs": [], "params": {"question": "make it better"}}]})
    planner = Planner(llm, R, AVAILABLE | {"answer_text", "combine"})
    res = ev.run_eval(R, planner, cases, available=AVAILABLE | {"answer_text", "combine"})
    assert [r["llm_ok"] for r in res["rows"]] == [True, True, False] and res["llm_correct"] == 2
    assert "<<<TEXT: say hello sir" in llm.seen[0][-1]["content"]                       # files-only: perceived text was supplied up front
    assert "action plan, wanted ask" in res["rows"][2]["llm_why"] and res["llm_median_s"] >= 0


def test_the_system_column_is_the_llm_where_the_app_uses_it_and_the_rules_otherwise():
    cases = [c for c in ev.CASES if c.id in ("plain-question", "speak-plain")]
    # plain-question has no files and no media words: the app never asks the LLM, so a nonsense LLM answer must not count against it
    ask = {"understanding": "?", "action": "ask", "question": "what?"}
    llm = ScriptedLLM(ask, ask, ask)                      # the plain question is bounced once ("answer it") and then given up on
    res = ev.run_eval(R, Planner(llm, R, AVAILABLE | {"answer_text", "combine"}), cases, available=AVAILABLE | {"answer_text", "combine"})
    speak, plain = res["rows"]                          # CASES order
    assert plain["llm_ok"] is False and plain["system_ok"] is True and plain["system_used"] == "rules"
    assert speak["llm_ok"] is False and speak["system_ok"] is False and speak["system_used"] == "llm"
    assert res["system_correct"] == 1


def test_when_the_llm_planner_gives_up_the_system_column_uses_the_rules():
    from neuroroute.multimodal.planner import PlannerUnavailable
    cases = [c for c in ev.CASES if c.id == "speak-plain"]
    res = ev.run_eval(R, Planner(ScriptedLLM(PlannerUnavailable("down")), R, AVAILABLE | {"answer_text", "combine"}), cases,
                      available=AVAILABLE | {"answer_text", "combine"})
    row = res["rows"][0]
    assert row["llm_ok"] is False and row["system_ok"] is True and row["system_used"] == "rules"