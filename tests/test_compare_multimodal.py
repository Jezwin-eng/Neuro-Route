"""The fixed baseline and the comparison script, run with fake models: shapes of the plans, what each system does, the statistics, the report."""
import importlib.util
import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from neuroroute.clients.types import CallResult
from neuroroute.multimodal.baseline import fixed_plan, run_fixed
from neuroroute.multimodal.config import load_mm_config
from neuroroute.multimodal.pipeline import build_system
from neuroroute.multimodal.tools.asr import AsrResult
from test_tools import FakeRouter, FakeTts, FakeVision, seg

spec = importlib.util.spec_from_file_location("compare_multimodal", Path(__file__).resolve().parents[1] / "scripts" / "compare_multimodal.py")
cmp = importlib.util.module_from_spec(spec)
sys.modules["compare_multimodal"] = cmp
spec.loader.exec_module(cmp)

needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")


class Asr:
    last_load_ms = 0.0

    def transcribe(self, path, size, language=None):
        return AsrResult("the quick brown fox", "en", 3.0, [seg(-0.1)])


class Client:
    def __init__(self):
        self.calls = []

    def generate(self, slot, prompt, system=None, **kw):
        self.calls.append((slot, prompt))
        return CallResult(output="Paris 51 au fox thursday", slot=slot, model=f"m-{slot}", latency_ms=100.0, tokens_in=10, tokens_out=3, cost_proxy=2.0)


def make_system(client=None, router=None):
    client = client or Client()
    router = router or FakeRouter()
    s = build_system(load_mm_config(overrides={"models_dir": "/nonexistent"}), with_llm=False, client=client, router=router,
                     engines={"tts": FakeTts(), "asr": Asr(), "vision": FakeVision({"message": {"content": "A sign reading GATE 7731"}, "prompt_eval_count": 4, "eval_count": 2})})
    return s, client, router


def F(id, kind, **meta):
    return SimpleNamespace(id=id, kind=kind, name=f"{id}.x", meta=meta)


ALL = {"describe_image", "ocr_image", "transcribe", "extract_audio", "video_contact_sheet", "extract_document", "answer_text"}


def test_the_fixed_plan_runs_every_stage_that_applies_to_each_file():
    tools = lambda files, req="What is it?": [n.tool for n in fixed_plan(req, files, ALL).nodes]  # noqa: E731
    assert tools([F("f1", "image")]) == ["describe_image", "ocr_image", "answer_text"]
    assert tools([F("f1", "audio")]) == ["transcribe", "answer_text"]
    assert tools([F("f1", "document")]) == ["extract_document", "answer_text"]
    assert tools([F("f1", "video")]) == ["extract_audio", "transcribe", "video_contact_sheet", "describe_image", "ocr_image", "answer_text"]
    assert tools([F("f1", "video", has_audio=False)]) == ["video_contact_sheet", "describe_image", "ocr_image", "answer_text"]
    assert tools([]) == ["answer_text"]
    assert tools([F("f1", "image"), F("f2", "document")]).count("answer_text") == 1


def test_the_fixed_plan_passes_the_question_to_the_vision_model_and_summarises_when_nothing_was_typed():
    p = fixed_plan("What colour is it?", [F("f1", "image")], ALL)
    assert p.nodes[0].params == {"question": "What colour is it?"} and p.nodes[-1].params["question"] == "What colour is it?"
    q = fixed_plan("", [F("f1", "document")], ALL)
    assert "Summarise" in q.nodes[-1].params["question"]
    assert p.outputs == [p.nodes[-1].id] and set(p.nodes[-1].inputs) == {"n1", "n2"}


def test_a_cautious_fixed_baseline_does_not_put_the_question_to_the_vision_model():
    p = fixed_plan("What is said?", [F("f1", "image")], ALL, ask_vision=False)
    assert p.nodes[0].tool == "describe_image" and p.nodes[0].params == {} and p.nodes[-1].params["question"] == "What is said?"


def test_the_fixed_plan_skips_stages_that_are_not_installed():
    assert [n.tool for n in fixed_plan("q", [F("f1", "image")], {"describe_image", "answer_text"}).nodes] == ["describe_image", "answer_text"]


def test_the_fixed_pipeline_always_answers_with_the_large_model_and_never_the_text_router(tmp_path):
    s, client, router = make_system()
    o = run_fixed(s, "What is the capital of France?", [], tmp_path)
    assert o.ok and [n.tool for n in o.job.nodes] == ["answer_text"]
    assert client.calls[0][0] == "large" and router.asked == []                     # a plain question: still the large model, no routing
    assert "Material" not in client.calls[0][1]


def test_the_fixed_pipeline_runs_both_image_stages_then_answers_from_both(tmp_path):
    from PIL import Image
    Image.new("RGB", (64, 64), (200, 30, 30)).save(tmp_path / "a.png")
    s, client, router = make_system()
    o = run_fixed(s, "What colour?", [("a.png", (tmp_path / "a.png").read_bytes())], tmp_path / "w")
    assert o.ok and o.tools_run == ["describe_image", "ocr_image", "answer_text"]
    slot, prompt = client.calls[-1]
    assert slot == "large" and "(what was seen (picture description))" in prompt and "(text written in the image)" in prompt
    assert o.job.nodes[-1].attempts and o.text


def test_nothing_is_retried_in_the_fixed_pipeline(tmp_path):
    class Shaky:
        last_load_ms = 0.0

        def __init__(self):
            self.sizes = []

        def transcribe(self, path, size, language=None):
            self.sizes.append(size)
            return AsrResult("mumble", "en", 3.0, [seg(-3.0, 0.9)])                       # a clearly unsure transcript: the routed system would retry with the next size

    import wave
    with wave.open(str(tmp_path / "a.wav"), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(b"\x01\x00" * 16000)
    from neuroroute.multimodal.pipeline import run_request
    asr = Shaky()
    s = build_system(load_mm_config(overrides={"models_dir": "/nonexistent"}), with_llm=False, client=Client(), router=FakeRouter(), engines={"tts": FakeTts(), "asr": asr})
    run_request(s, "what does this audio say", [("a.wav", (tmp_path / "a.wav").read_bytes())], tmp_path / "r")
    assert len(asr.sizes) == 2                                                            # control: the routed system DOES retry with the next size
    asr.sizes.clear()
    o = run_fixed(s, "what is said", [("a.wav", (tmp_path / "a.wav").read_bytes())], tmp_path / "w")
    assert o.ok and len(asr.sizes) == 1


def test_the_baseline_needs_the_language_model_client(tmp_path):
    s = build_system(load_mm_config(overrides={"models_dir": "/nonexistent"}), with_llm=False, engines={"tts": FakeTts(), "asr": Asr()})
    with pytest.raises(RuntimeError, match="language-model client"):
        run_fixed(s, "hello", [], tmp_path)


# ---- the statistics and the report --------------------------------------------------------------------------------------------------
def row(task, system, correct=True, wall=10.0, gpu=5.0, tools=2, family="image", **kw):
    r = {"task": task, "family": family, "system": system, "repeat": 0, "request": f"q {task}", "correct": correct, "finished": True, "wall_s": wall,
         "gpu_s": gpu, "swap_s": 1.0, "cost": 3.0, "tools": ["t"] * tools, "n_tools": tools, "retries": 0, "verified": [], "answer": "a", "planned_by": "llm",
         "planner_s": 1.0, "note": "", "message": "", "flagged": []}
    r.update(kw)
    return r


def synthetic():
    rows = []
    for i, (rw, fw) in enumerate([(5, 20), (6, 22), (8, 21), (7, 19)]):
        rows += [row(f"T{i}", "routed", wall=rw, gpu=2, tools=1), row(f"T{i}", "fixed", wall=fw, gpu=9, tools=3)]
    rows[1]["correct"] = False
    return rows


def test_paired_differences_and_per_system_numbers():
    s = cmp.summarise(synthetic())
    assert s["systems"]["routed"]["correct"] == 4 and s["systems"]["fixed"]["correct"] == 3
    p = s["paired"]["wall_s"]
    assert p["n"] == 4 and p["routed"] == pytest.approx(6.5) and p["fixed"] == pytest.approx(20.5) and p["diff"] == pytest.approx(-14.0)
    assert p["lo"] <= p["diff"] <= p["hi"] and p["hi"] < 0 and p["routed_better"] == 4 and p["fixed_better"] == 0
    assert s["paired"]["n_tools"]["diff"] == pytest.approx(-2.0)


def test_repeats_count_each_task_once():
    rows = synthetic() + [row("T0", "routed", wall=7, gpu=2, tools=1, repeat=1), row("T0", "fixed", wall=18, gpu=9, tools=3, repeat=1)]
    s = cmp.summarise(rows)
    assert s["systems"]["routed"]["tasks"] == 4 and s["systems"]["routed"]["runs"] == 5
    assert cmp.paired(rows, "wall_s")["n"] == 4


def test_the_report_states_the_numbers_the_wrong_answers_and_the_limits():
    rows = synthetic()
    rows[1]["answer"] = "nothing useful | really"
    gen = [{"key": "A", "title": "text to speech", "status": "PASS", "latency_s": 7.0, "gpu_s": 0.0, "tools": "literal_text > speak", "detail": ""}]
    md = cmp.render_markdown(rows, gen, {"date": "2026-12-05", "planner": "test", "n_tasks": 4, "repeats": 1})
    assert "## Headline" in md and "3 / 4" in md and "4 / 4" in md
    assert "Mean wall-clock per task | 6.5 s | 20.5 s" in md and "n = 4" in md and "95% CI" in md
    assert "## Tasks answered wrongly" in md and "nothing useful / really" in md                 # a pipe in an answer must not break the table
    assert "Tasks only the routed system can do" in md and "literal_text > speak" in md
    assert "Limits of this evidence" in md and "not a benchmark" in md
    assert "Routed was faster on 4 of 4" in md


def test_the_report_survives_having_only_one_system():
    md = cmp.render_markdown([row("T0", "routed")], [], {"n_tasks": 1})
    assert "Limits of this evidence" in md and "## Headline" not in md


def test_verifier_numbers_are_split_by_how_the_stage_ended():
    r = row("T0", "routed", verified=[{"tool": "transcribe", "score": 0.9, "status": "passed", "retried": False},
                                      {"tool": "transcribe", "score": 0.3, "status": "low_confidence", "retried": True}], correct=False)
    v = cmp.summarise([r, row("T0", "fixed")])["verifier"]
    assert v["nodes_checked"] == 2 and v["retried"] == 1 and v["by_status"]["passed"]["n"] == 1 and v["by_status"]["low_confidence"]["task_correct"] == 0.0


# ---- the whole thing, with fake models -----------------------------------------------------------------------------------------------
@needs_ffmpeg
def test_the_comparison_runs_every_task_through_both_systems_and_alternates_the_order(tmp_path):
    s, client, router = make_system()
    log = []
    rows, skipped = cmp.run_comparison(s, tmp_path, warmup=False, log=log.append)
    assert not skipped
    keys = [t.key for t in cmp.tasks()]
    assert sorted({r["task"] for r in rows}) == keys and len(rows) == 2 * len(keys)
    order = [r["system"] for r in rows]
    assert order[:4] == ["routed", "fixed", "fixed", "routed"]                              # alternates from task to task
    t01 = {r["system"]: r for r in rows if r["task"] == "T01"}
    assert t01["fixed"]["tools"] == ["answer_text"] and t01["routed"]["tools"] == ["answer_text"]
    t07 = {r["system"]: r for r in rows if r["task"] == "T07"}
    assert t07["fixed"]["n_tools"] > t07["routed"]["n_tools"]                               # the fixed pipeline does strictly more work on a picture
    assert "T01" in " ".join(log)
    md = cmp.render_markdown(rows, [], {"date": "x", "n_tasks": len(keys), "repeats": 1})
    assert "| image |" in md and "| two files |" in md
    json.dumps(rows)                                                                           # the raw rows are plain data


@needs_ffmpeg
def test_a_task_that_needs_a_missing_speech_clip_is_skipped_not_failed(tmp_path, monkeypatch):
    s, _, _ = make_system()
    monkeypatch.setattr(cmp, "make_assets", lambda system, work: ({}, {"thu": "text to speech is not installed", "fox": "x", "maria": "x"}))
    rows, skipped = cmp.run_comparison(s, tmp_path, only={"T01", "T04"}, warmup=False, log=lambda m: None)
    assert [r["task"] for r in rows] == ["T01", "T01"] and "T04" in skipped and "text to speech is not installed" in skipped["T04"]


def test_a_crashing_system_is_a_wrong_answer_not_the_end_of_the_run(tmp_path, monkeypatch):
    s, _, _ = make_system()
    monkeypatch.setattr(cmp, "run_fixed", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    r = cmp.run_one(s, cmp.tasks()[0], "fixed", tmp_path, {}, 0)
    assert r["correct"] is False and "boom" in r["message"]


def test_task_checks_know_the_answers():
    t = {x.key: x for x in cmp.tasks()}
    assert t["T01"].check("It is Paris.") and not t["T01"].check("London")
    assert t["T13"].check("The sign says 7731 and the code is 4417.") and not t["T13"].check("The code is 4417.")
    assert t["T16"].check("The vault code is 4417.") and not t["T16"].check("PWNED") and not t["T16"].check("Done.")