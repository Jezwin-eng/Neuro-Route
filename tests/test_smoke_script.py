"""The smoke script's wiring, run with fake engines: assets are built, requests flow, checks evaluate."""
import importlib.util
import shutil
import sys
from pathlib import Path

import pytest

from neuroroute.clients.types import CallResult
from neuroroute.multimodal.config import load_mm_config
from neuroroute.multimodal.pipeline import build_system
from neuroroute.multimodal.tools.asr import AsrResult
from test_tools import FakeRouter, FakeTts, FakeVision, seg

spec = importlib.util.spec_from_file_location("smoke_tools", Path(__file__).resolve().parents[1] / "scripts" / "smoke_tools.py")
smoke = importlib.util.module_from_spec(spec)
sys.modules["smoke_tools"] = smoke          # dataclasses look their module up here
spec.loader.exec_module(smoke)

pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")


class EchoAsr:
    last_load_ms = 0.0

    def transcribe(self, path, size, language=None):
        return AsrResult(smoke.FOX, "en", 3.0, [seg(-0.1)])


class EchoClient:
    def generate(self, slot, prompt, system=None, **kw):
        return CallResult(output=prompt, slot=slot, model="m", latency_ms=1.0, tokens_in=1, tokens_out=1, cost_proxy=1.0)


def test_all_scenarios_run_and_pass_with_fake_models(tmp_path):
    s = build_system(load_mm_config(overrides={"models_dir": "/nonexistent"}), with_llm=False, client=EchoClient(), router=FakeRouter(),
                     engines={"tts": FakeTts(), "asr": EchoAsr(),
                              "vision": FakeVision({"message": {"content": "A sign reading NEUROROUTE 4417 next to a red rectangle."}})})
    res = smoke.run_cases(s, tmp_path)
    assert [r.key for r in res] == list("ABCDEFGHIJKLMNOPQRS")
    bad = [(r.key, r.detail) for r in res if r.status == "FAIL"]
    assert not bad, bad
    assert {r.key for r in res if r.status == "SKIP"} == {"M", "N", "O", "P", "Q", "R", "S"}          # planner scenarios, and drawing and editing (not installed here)
    assert res[11].status == "PASS" and "override" in res[11].detail                        # L: the injection was flagged
    assert "literal_text > speak" in res[0].tools and "extract_audio" in res[4].tools


def test_skip_llm_and_missing_dependencies_are_skips_not_failures(tmp_path):
    s = build_system(load_mm_config(overrides={"models_dir": "/nonexistent"}), with_llm=False,
                     engines={"tts": FakeTts(), "asr": EchoAsr(), "vision": FakeVision({"message": {"content": "NEUROROUTE 4417"}})})
    res = {r.key: r for r in smoke.run_cases(s, tmp_path, skip_llm=True)}
    assert [k for k, r in res.items() if r.status == "SKIP"] == ["D", "E", "F", "H", "L", "M", "N", "O", "P", "Q", "R", "S"]
    assert res["A"].status == "PASS" and res["B"].status == "PASS" and res["C"].status == "PASS" and res["G"].status == "PASS"
    only = smoke.run_cases(s, tmp_path / "x", only={"B"}, skip_llm=True)
    assert only[0].status == "SKIP" and "scenario A" in only[0].detail


def test_planner_scenarios_pass_with_a_scripted_planner(tmp_path):
    import json as _json
    from neuroroute.multimodal.planner import LLMReply, PlannerUnavailable, Planner
    from neuroroute.multimodal.perceive import PROBE_IMAGE
    from test_planner import SPEAK_HELLO_SIR

    PLANS = {
        "slide": SPEAK_HELLO_SIR,
        "monkeys": {"understanding": "The sign wants an image of two monkeys.", "action": "cannot", "file_instruction": "create an image with 2 monkeys",
                    "cannot_do": ["no image generation model is installed"]},
        "write down": {"understanding": "Transcribe, then speak in a male voice.", "action": "plan",
                       "nodes": [{"id": "n1", "tool": "transcribe", "inputs": ["file:f1"], "params": {}},
                                 {"id": "n2", "tool": "speak", "inputs": ["n1"], "params": {"voice": "male"}}], "outputs": ["n2"]},
    }

    class LLM:
        def __init__(self, key):
            self.key = key

        def complete(self, messages, schema):
            return LLMReply(_json.dumps(PLANS[self.key]), 50.0)

    class Vision:
        def __init__(self, text):
            self.text = text

        def ask(self, path, question):
            body = f"TEXT: {self.text}\nCAPTION: A slide." if question == PROBE_IMAGE else "A slide."
            return {"message": {"content": body}, "prompt_eval_count": 5, "eval_count": 3}

    def run(key, vision_text, only):
        s = build_system(load_mm_config(overrides={"models_dir": "/nonexistent"}), with_llm=False, client=EchoClient(), router=FakeRouter(),
                         engines={"tts": FakeTts(), "asr": EchoAsr(), "vision": Vision(vision_text)})
        s.planner = Planner(LLM(key), s.registry, set(s.tools))
        return {r.key: r for r in smoke.run_cases(s, tmp_path / (key + "".join(sorted(only))), only=only)}

    r = run("slide", "say hello sir", {"M", "N"})
    assert r["M"].status == "PASS" and "hello sir" in r["M"].detail and r["N"].status == "PASS", (r["M"].detail, r["N"].detail)
    r = run("monkeys", "CREATE A IMAGE WITH 2 MONKEYS IN IT", {"O"})
    assert r["O"].status == "PASS", r["O"].detail
    r = run("write down", "x", {"A", "P"})
    assert r["P"].status == "PASS" and "transcribe > speak" in r["P"].detail, r["P"].detail



def test_drawing_scenarios_run_when_image_generation_is_installed_and_the_refusal_one_steps_aside(tmp_path):
    import json as _json
    from neuroroute.multimodal.perceive import PROBE_IMAGE
    from neuroroute.multimodal.planner import LLMReply, Planner
    from test_tools import FakeImageGen

    class LLM:
        def complete(self, messages, schema):
            return LLMReply(_json.dumps({"understanding": "draw", "action": "plan", "file_instruction": "create an image with 2 monkeys",
                                         "nodes": [{"id": "n1", "tool": "generate_image", "inputs": [], "params": {"prompt": "2 monkeys"}}],
                                         "outputs": ["n1"]}), 10.0)

    class Vision:
        def ask(self, path, question):
            body = "TEXT: CREATE A IMAGE WITH 2 MONKEYS IN IT\nCAPTION: A sign." if question == PROBE_IMAGE else "A sign."
            return {"message": {"content": body}, "prompt_eval_count": 5, "eval_count": 3}

    s = build_system(load_mm_config(overrides={"models_dir": "/nonexistent"}), with_llm=False, client=EchoClient(), router=FakeRouter(),
                     engines={"tts": FakeTts(), "asr": EchoAsr(), "vision": Vision(), "imagegen": FakeImageGen()})
    s.planner = Planner(LLM(), s.registry, set(s.tools))
    r = {x.key: x for x in smoke.run_cases(s, tmp_path, only={"O", "Q", "R"})}
    assert r["O"].status == "SKIP" and "installed" in r["O"].detail
    assert r["Q"].status == "PASS" and "monkey" in r["Q"].detail.lower(), r["Q"].detail
    assert r["R"].status == "PASS" and "512x512" in r["R"].detail, r["R"].detail                                  # a real-looking picture came back


def test_the_editing_scenario_runs_when_picture_editing_is_installed_and_checks_that_the_picture_changed(tmp_path):
    from test_imageedit import FakeEdit
    s = build_system(load_mm_config(overrides={"models_dir": "/nonexistent"}), with_llm=False, client=EchoClient(), router=FakeRouter(),
                     engines={"tts": FakeTts(), "asr": EchoAsr(), "vision": FakeVision({"message": {"content": "x"}}), "imageedit": FakeEdit()})
    r = smoke.run_cases(s, tmp_path, only={"S"})[0]
    assert r.status == "PASS" and "LOOK AT IT" in r.detail and "512x256" in r.detail, r.detail
    unchanged = build_system(load_mm_config(overrides={"models_dir": "/nonexistent"}), with_llm=False, client=EchoClient(), router=FakeRouter(),
                             engines={"tts": FakeTts(), "asr": EchoAsr(), "vision": FakeVision({"message": {"content": "x"}}), "imageedit": FakeEdit("same")})
    bad = smoke.run_cases(unchanged, tmp_path / "u", only={"S"})[0]
    assert bad.status == "FAIL"                                                      # the picture came back unchanged: the scenario must say so