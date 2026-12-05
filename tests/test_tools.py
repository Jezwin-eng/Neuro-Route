"""Multimodal tools with fake engines (real ffmpeg / Pillow / pypdf / python-docx where they exist)."""
import base64
import io
import shutil
import subprocess
import time
import urllib.error
import wave
from pathlib import Path
from types import SimpleNamespace

import pytest

from neuroroute.clients.tracker import Tracker
from neuroroute.clients.types import CallResult
from neuroroute.multimodal.config import load_mm_config
from neuroroute.multimodal.graph import Node, Plan, check
from neuroroute.multimodal.registry import default_registry
from neuroroute.multimodal.rules import FileFact, rule_plan
from neuroroute.multimodal.runner import GraphRunner, Tool, ToolContext, ToolError, ToolResult, Value
from neuroroute.multimodal.tools import build_tools, file_values
from neuroroute.multimodal.tools.asr import AsrResult, asr_confidence, make_transcribe, wer
from neuroroute.multimodal.tools.docs import DOCX, PDF, make_extract_document
from neuroroute.multimodal.tools.media import grid, make_extract_audio, make_video_contact_sheet
from neuroroute.multimodal.tools.text import GROUNDED, make_answer_text, make_combine, pack_context
from neuroroute.multimodal.tools.tts import chunk_text, make_speak, pick_voice, write_wav
from neuroroute.multimodal.tools.vision import OllamaVision, make_describe_image, prepare_image

R = default_registry()
MM = load_mm_config(overrides={"models_dir": "/nonexistent"})
needs_ffmpeg = pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="ffmpeg not installed")


def ctx(tmp_path):
    return ToolContext(tmp_path / "job")


def run_tool(tool, ins, params=None, variant="default", tmp_path=None):
    return tool.run(ToolContext((tmp_path or Path("/tmp")) / "job"), ins, params or {}, variant)


# ---- documents --------------------------------------------------------------------------------------------------------
def minimal_pdf(text: str) -> bytes:
    objs = ["<< /Type /Catalog /Pages 2 0 R >>", "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>"]
    stream = f"BT /F1 14 Tf 72 700 Td ({text}) Tj ET"
    objs += [f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream", "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    out, offs = b"%PDF-1.4\n", []
    for i, o in enumerate(objs, 1):
        offs.append(len(out))
        out += f"{i} 0 obj\n{o}\nendobj\n".encode()
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode() + b"".join(f"{o:010d} 00000 n \n".encode() for o in offs)
    return out + f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF".encode()


def test_extract_pdf_docx_text_and_limits(tmp_path):
    import docx
    pdf = tmp_path / "a.pdf"
    pdf.write_bytes(minimal_pdf("The vault code is 4417"))
    d = docx.Document()
    d.add_paragraph("Quarterly report")
    t = d.add_table(rows=1, cols=2)
    t.rows[0].cells[0].text, t.rows[0].cells[1].text = "Revenue", "42"
    dx = tmp_path / "a.docx"
    d.save(dx)
    tool = make_extract_document(R["extract_document"])
    r = run_tool(tool, [Value("document", path=pdf, meta={"mime": PDF})], {"max_chars": 20000}, tmp_path=tmp_path)
    assert "vault code is 4417" in r.value.text and r.meta["pages"] == 1
    r = run_tool(tool, [Value("document", path=dx, meta={"mime": DOCX})], {"max_chars": 20000}, tmp_path=tmp_path)
    assert "Quarterly report" in r.value.text and "Revenue | 42" in r.value.text
    r = run_tool(tool, [Value("text", text="x" * 900)], {"max_chars": 500}, tmp_path=tmp_path)
    assert len(r.value.text) == 500 and r.meta["truncated"] is True


def test_extract_document_failures_are_clean_tool_errors(tmp_path):
    from pypdf import PdfWriter
    blank = tmp_path / "blank.pdf"
    w = PdfWriter()
    w.add_blank_page(200, 200)
    w.write(blank)
    bad = tmp_path / "bad.pdf"
    bad.write_bytes(b"%PDF-1.4 not really")
    tool = make_extract_document(R["extract_document"])
    for v, frag in [(Value("document", path=blank, meta={"mime": PDF}), "no text found"),
                    (Value("document", path=bad, meta={"mime": PDF}), "could not read"),
                    (Value("document", path=blank, meta={"mime": "application/vnd.ms-excel", "format": "xlsx"}), "unsupported")]:
        with pytest.raises(ToolError, match=frag):
            run_tool(tool, [v], {"max_chars": 100}, tmp_path=tmp_path)


def test_pdf_page_cap_is_reported(tmp_path):
    from pypdf import PdfReader, PdfWriter
    p = tmp_path / "two.pdf"
    src = tmp_path / "one.pdf"
    src.write_bytes(minimal_pdf("page text"))
    w = PdfWriter()
    for _ in range(3):
        w.add_page(PdfReader(src).pages[0])
    w.write(p)
    r = run_tool(make_extract_document(R["extract_document"], doc_pages=2), [Value("document", path=p, meta={"mime": PDF})],
                 {"max_chars": 5000}, tmp_path=tmp_path)
    assert r.meta["pages"] == 3 and r.meta["pages_read"] == 2 and "first 2 of 3" in r.meta["note"]


# ---- ffmpeg tools (real ffmpeg) ---------------------------------------------------------------------------------------------
@pytest.fixture
def video(tmp_path):
    p = tmp_path / "v.mp4"
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=duration=2:size=160x120:rate=10",
                    "-f", "lavfi", "-i", "sine=frequency=440:duration=2", "-shortest", "-pix_fmt", "yuv420p", str(p)], check=True)
    return p


@needs_ffmpeg
def test_extract_audio_makes_16k_mono_wav(tmp_path, video):
    r = run_tool(make_extract_audio(R["extract_audio"]), [Value("video", path=video, meta={"duration": 2.0, "has_audio": True})], tmp_path=tmp_path)
    with wave.open(str(r.value.path)) as w:
        assert (w.getframerate(), w.getnchannels()) == (16000, 1) and 1.5 < w.getnframes() / 16000 < 2.5
    with pytest.raises(ToolError, match="no audio track"):
        run_tool(make_extract_audio(R["extract_audio"]), [Value("video", path=video, meta={"has_audio": False})], tmp_path=tmp_path)
    with pytest.raises(ToolError, match="failed"):
        run_tool(make_extract_audio(R["extract_audio"]), [Value("video", path=tmp_path / "missing.mp4", meta={})], tmp_path=tmp_path)


@needs_ffmpeg
def test_contact_sheet_tiles_frames_into_one_image(tmp_path, video):
    from PIL import Image
    r = run_tool(make_video_contact_sheet(R["video_contact_sheet"]), [Value("video", path=video, meta={"duration": 2.0})],
                 {"frames": 9}, tmp_path=tmp_path)
    assert r.value.type == "image" and r.meta["frames"] == 9
    with Image.open(r.value.path) as im:
        assert im.size[0] == 3 * im.size[0] // 3 and im.size[0] > im.size[1] * 1.2     # 3x3 grid of 4:3 frames
    assert not list((tmp_path / "job").glob("frames_*"))                                 # scratch frames removed
    with pytest.raises(ToolError, match="length"):
        run_tool(make_video_contact_sheet(R["video_contact_sheet"]), [Value("video", path=video, meta={})], {"frames": 4}, tmp_path=tmp_path)
    assert grid(9) == (3, 3) and grid(4) == (2, 2) and grid(10) == (4, 3)


# ---- ASR ----------------------------------------------------------------------------------------------------------------------
class FakeAsr:
    def __init__(self, results):
        self.results, self.calls, self.last_load_ms = list(results), [], 0.0

    def transcribe(self, path, size, language=None):
        self.calls.append((size, language))
        r = self.results.pop(0)
        return r(size) if callable(r) else r


def seg(logp, nsp=0.0, a=0.0, b=2.0):
    return {"start": a, "end": b, "avg_logprob": logp, "no_speech_prob": nsp}


def test_asr_confidence_behaviour():
    assert asr_confidence([]) == 0.0
    assert asr_confidence([seg(-0.05)]) > 0.9
    assert asr_confidence([seg(-1.5)]) < 0.3
    assert asr_confidence([seg(-0.05, nsp=0.9)]) < 0.15                      # probably not speech
    long_good, short_bad = seg(-0.05, a=0, b=9), seg(-2.0, a=9, b=10)
    assert 0.7 < asr_confidence([long_good, short_bad]) < 0.9               # weighted by duration


@pytest.mark.parametrize("ref,hyp,want", [("hello world", "Hello, world!", 0.0), ("hello world", "hello word", 0.5),
                                          ("a b c d", "a b", 0.5), ("", "", 0.0), ("", "x", 1.0), ("it's fine", "it’s fine", 0.0)])
def test_wer(ref, hyp, want):
    assert wer(ref, hyp) == pytest.approx(want)


def test_transcribe_escalates_from_small_to_medium_when_unsure(tmp_path):
    asr = FakeAsr([AsrResult("mumble", "en", 4.0, [seg(-1.4)]), AsrResult("the meeting is at noon", "en", 4.0, [seg(-0.1)])])
    r = GraphRunner(R, {"transcribe": make_transcribe(R["transcribe"], asr, {"small": "small", "medium": "medium"})}, Tracker())
    plan = Plan([Node("n1", "transcribe", ["file:f1"])], ["n1"])
    res = r.run(plan, {"f1": Value("audio", path=tmp_path / "a.wav")}, ctx(tmp_path))
    n = res.nodes[0]
    assert [c[0] for c in asr.calls] == ["small", "medium"] and n.variant == "medium" and n.stop_reason == "confidence_passed"
    assert res.outputs[0].text == "the meeting is at noon" and res.outputs[0].meta["asr_model"] == "medium"


def test_transcribe_silence_is_flagged_not_hidden(tmp_path):
    asr = FakeAsr([AsrResult("", "en", 3.0, []), AsrResult("", "en", 3.0, [])])
    r = GraphRunner(R, {"transcribe": make_transcribe(R["transcribe"], asr, {"small": "small", "medium": "medium"})}, Tracker())
    res = r.run(Plan([Node("n1", "transcribe", ["file:f1"])], ["n1"]), {"f1": Value("audio", path=tmp_path / "a.wav")}, ctx(tmp_path))
    assert res.nodes[0].status == "low_confidence" and res.outputs[0].text == "" and res.ok


# ---- TTS ------------------------------------------------------------------------------------------------------------------------
class FakeTts:
    last_load_ms = 0.0

    def __init__(self):
        self.spoken = []

    def voices(self):
        return ["af_heart", "af_bella", "am_michael", "am_adam", "bf_emma"]

    def synthesize(self, text, voice, speed):
        import numpy as np
        self.spoken.append((text, voice, speed))
        return np.sin(np.linspace(0, 200, 2400)).astype("float32"), 24000


def test_pick_voice_and_chunking():
    v = FakeTts().voices()
    assert pick_voice(v, "female", "default") == "af_heart" and pick_voice(v, "female", "alternate") == "af_bella"
    assert pick_voice(v, "male", "default") == "am_michael"
    assert pick_voice(["af_nova", "af_x"], "female", "default") == "af_nova"             # unknown pack: prefix fallback
    with pytest.raises(ToolError, match="no male voice"):
        pick_voice(["af_heart"], "male", "default")
    assert chunk_text("Hi there. How are you? Fine.", 280) == ["Hi there. How are you? Fine."]
    pieces = chunk_text("word " * 200, 100)
    assert all(len(p) <= 100 for p in pieces) and " ".join(pieces).split() == ("word " * 200).split()
    assert chunk_text("   ") == []


def test_write_wav_round_trips(tmp_path):
    import numpy as np
    p = tmp_path / "x.wav"
    write_wav(p, np.array([0.0, 0.5, -0.5, 2.0]), 16000)
    with wave.open(str(p)) as w:
        assert w.getnframes() == 4 and w.getframerate() == 16000 and w.getsampwidth() == 2


def test_speak_end_to_end_from_the_rule_planner_with_verification(tmp_path):
    tts = FakeTts()
    asr = FakeAsr([AsrResult("Hello world", "en", 1.0, [seg(-0.1)])])
    tools = build_tools(R, MM, engines={"tts": tts, "asr": asr})
    plan = rule_plan("Say Hello world in a girl voice", [], R)
    plan, errs = check(plan, R, {})
    assert not errs
    res = GraphRunner(R, tools, Tracker()).run(plan, {}, ctx(tmp_path))
    assert res.ok and res.outputs[0].type == "audio" and Path(res.outputs[0].path).exists()
    assert tts.spoken[0][:2] == ("Hello world", "af_heart") and res.nodes[1].score == 1.0
    assert res.nodes[1].stop_reason == "confidence_passed" and res.outputs[0].meta["heard"] == "Hello world"
    assert [n.slot for n in res.trace.nodes] == ["literal_text", "speak", "speak:verify"]


def test_speak_bad_round_trip_retries_with_the_alternate_voice(tmp_path):
    tts = FakeTts()
    asr = FakeAsr([AsrResult("hello word", "en", 1.0, []), AsrResult("hello world", "en", 1.0, [])])
    tools = build_tools(R, MM, engines={"tts": tts, "asr": asr})
    plan, _ = check(rule_plan('Say "hello world" in a man\'s voice', [], R), R, {})
    res = GraphRunner(R, tools, Tracker()).run(plan, {}, ctx(tmp_path))
    assert [v for _, v, _ in tts.spoken] == ["am_michael", "am_adam"] and res.nodes[1].variant == "alternate"
    assert res.nodes[1].score == 1.0 and res.nodes[1].attempts[0]["score"] == pytest.approx(0.5)


def test_speak_truncates_long_text_and_says_so(tmp_path):
    tool = make_speak(R["speak"], FakeTts(), FakeAsr([]), max_chars=50, chunk_chars=30)
    r = run_tool(tool, [Value("text", text="word " * 40)], {"voice": "female", "speed": 1.0}, tmp_path=tmp_path)
    assert "first 50 characters" in r.value.meta["note"] and len(r.value.meta["spoken_text"]) <= 50
    with pytest.raises(ToolError, match="no text"):
        run_tool(tool, [Value("text", text="  ")], {"voice": "female"}, tmp_path=tmp_path)


def test_verifier_time_is_part_of_the_nodes_latency(tmp_path):
    asr = FakeAsr([lambda size: (time.sleep(0.05), AsrResult("hi", "en", 1.0, []))[1]])
    tools = build_tools(R, MM, engines={"tts": FakeTts(), "asr": asr})
    plan, _ = check(rule_plan('say "hi"', [], R), R, {})
    res = GraphRunner(R, tools, Tracker()).run(plan, {}, ctx(tmp_path))
    ver = next(n for n in res.trace.nodes if n.slot == "speak:verify")
    assert ver.latency_ms >= 45 and res.nodes[1].latency_ms >= ver.latency_ms


# ---- vision -----------------------------------------------------------------------------------------------------------------------
def test_prepare_image_shrinks_and_rotates(tmp_path):
    from PIL import Image
    p = tmp_path / "big.png"
    Image.new("RGBA", (3000, 1500), (200, 10, 10, 128)).save(p)
    raw = base64.b64decode(prepare_image(p, 1024))
    with Image.open(io.BytesIO(raw)) as im:
        assert im.format == "JPEG" and max(im.size) == 1024 and im.mode == "RGB"
    bad = tmp_path / "bad.png"
    bad.write_bytes(b"not an image")
    with pytest.raises(ToolError, match="could not open"):
        prepare_image(bad)


class FakeImageGen:
    """Stands in for the diffusion model: a noisy picture, or (blank_first) a flat black one on its first call, to exercise the retry."""
    last_load_ms = 0.0

    def __init__(self, blank_first=0):
        self.calls, self.blank = [], blank_first

    def generate(self, prompt, seed, steps, size):
        from PIL import Image
        self.calls.append((prompt, seed, steps, size))
        if self.blank > 0:
            self.blank -= 1
            return Image.new("RGB", (size, size), (0, 0, 0))
        return Image.effect_noise((size, size), 80).convert("RGB")


class FakeVision:
    def __init__(self, reply):
        self.reply, self.asked = reply, []

    def ask(self, path, question):
        self.asked.append(question)
        return self.reply


def test_describe_image_tool_cleans_output_and_reports_tokens_and_load(tmp_path):
    eng = FakeVision({"model": "qwen3-vl:4b", "message": {"content": "<think>hmm</think>A red square."},
                      "prompt_eval_count": 300, "eval_count": 12, "load_duration": 900_000_000})
    r = run_tool(make_describe_image(R["describe_image"], eng), [Value("image", path=tmp_path / "x.png")],
                 {"question": "What colour?"}, tmp_path=tmp_path)
    assert r.value.text == "A red square." and (r.tokens_in, r.tokens_out) == (300, 12) and r.cold and r.load_ms == 900
    assert eng.asked == ["What colour?"]
    with pytest.raises(ToolError, match="no text"):
        run_tool(make_describe_image(R["describe_image"], FakeVision({"message": {"content": ""}})),
                 [Value("image", path=tmp_path / "x.png")], {}, tmp_path=tmp_path)


def test_ollama_vision_error_handling(tmp_path, monkeypatch):
    from PIL import Image
    img = tmp_path / "i.png"
    Image.new("RGB", (8, 8)).save(img)
    v = OllamaVision("http://x", "m")
    calls = []

    def http(code, body):
        return urllib.error.HTTPError("http://x", code, "err", {}, io.BytesIO(body))

    def think_unsupported(b):
        calls.append("think" in b)
        if "think" in b:
            raise http(400, b'{"error":"model does not support think"}')
        return {"message": {"content": "ok"}}
    monkeypatch.setattr(v, "_post", think_unsupported)
    assert v.ask(img, "q")["message"]["content"] == "ok" and calls == [True, False]

    def missing(b):
        raise http(404, b'{"error":"model not found"}')
    monkeypatch.setattr(v, "_post", missing)
    with pytest.raises(ToolError, match="ollama pull m"):
        v.ask(img, "q")

    def down(b):
        raise urllib.error.URLError("refused")
    monkeypatch.setattr(v, "_post", down)
    with pytest.raises(ToolError, match="cannot reach Ollama"):
        v.ask(img, "q")


# ---- text tools -------------------------------------------------------------------------------------------------------------------
class FakeClient:
    def __init__(self):
        self.calls = []

    def generate(self, slot, prompt, system=None, **kw):
        self.calls.append((slot, prompt, system))
        return CallResult(output=" The answer. ", slot=slot, model="qwen3-4b", latency_ms=700.0, tokens_in=50, tokens_out=5, cost_proxy=3.0)


class FakeRouter:
    def __init__(self):
        self.asked = []

    def answer(self, question, qid="adhoc", attachments=None, log_name="router.jsonl"):
        self.asked.append(question)
        node = CallResult(output="r", slot="small", model="qwen3-1.7b", latency_ms=300.0, tokens_in=10, tokens_out=4, cost_proxy=2.0, cached=True)
        trace = SimpleNamespace(latency_ms=300.0, tokens_in=10, tokens_out=4, cost_proxy=2.0, swap_ms=0.0, nodes=[node])
        return SimpleNamespace(output="Paris", gate=SimpleNamespace(bucket="easy"), trace=trace,
                               exec=SimpleNamespace(confidence=0.9, escalations=0, stop_reason="confidence_passed", answered_by="small"))


def test_pack_context_shares_the_budget_and_reports_cuts():
    text, cut = pack_context(["a" * 100, "b" * 100], 1000)
    assert text.startswith("<<<FILE DATA [1]") and "<<<FILE DATA [2]" in text and text.count("<<<END FILE DATA>>>") == 2 and cut is False
    text, cut = pack_context(["a" * 5000, "b" * 5000], 1000)
    assert cut is True and len(text) < 1400          # the budget is for the content; the fences add a little
    assert pack_context(["", "  "], 1000) == ("", False)


def test_answer_text_without_context_uses_the_text_router_and_with_context_the_medium_model(tmp_path):
    c, r = FakeClient(), FakeRouter()
    tool = make_answer_text(R["answer_text"], c, r)
    out = run_tool(tool, [], {"question": "Capital of France?"}, tmp_path=tmp_path)
    assert r.asked == ["Capital of France?"] and not c.calls and out.value.text == "Paris"
    assert out.latency_ms == 300 and out.model == "small" and out.value.meta["bucket"] == "easy" and out.cached
    out = run_tool(tool, [Value("text", text="The vault code is 4417.")], {"question": "What is the code?"}, tmp_path=tmp_path)
    slot, prompt, system = c.calls[0]
    assert slot == "medium" and "The vault code is 4417." in prompt and "<<<FILE DATA [1]" in prompt and "Question: What is the code?" in prompt and system == GROUNDED
    assert out.value.text == "The answer." and out.latency_ms == 700 and len(r.asked) == 1
    out = run_tool(tool, [Value("text", text="  ")], {"question": "Q?"}, tmp_path=tmp_path)           # empty material -> router, with a note
    assert len(r.asked) == 2 and "empty" in out.value.meta["note"]


def test_combine_merges_and_handles_nothing(tmp_path):
    c = FakeClient()
    tool = make_combine(R["combine"], c)
    out = run_tool(tool, [Value("text", text="frames: a cat"), Value("text", text="audio: meow")], {"instruction": "Describe it."}, tmp_path=tmp_path)
    assert "Task: Describe it." in c.calls[0][1] and "<<<FILE DATA [2]" in c.calls[0][1] and "audio: meow" in c.calls[0][1] and out.value.text == "The answer."
    assert run_tool(tool, [Value("text", text="")], {}, tmp_path=tmp_path).value.meta["note"] == "nothing to combine"


# ---- wiring -------------------------------------------------------------------------------------------------------------------------
def test_build_tools_installs_only_what_it_can():
    base = build_tools(R, MM, engines={"tts": FakeTts(), "asr": FakeAsr([]), "vision": FakeVision({})})
    assert "answer_text" not in base and "combine" not in base and "speak" in base and "describe_image" in base
    full = build_tools(R, MM, client=FakeClient(), router=FakeRouter(), engines={"tts": FakeTts(), "asr": FakeAsr([]), "vision": FakeVision({})})
    assert set(full) == set(R.names()) - {"enhance_image", "edit_image", "generate_image"}      # no torch/diffusers here: image generation is not installed
    with_img = build_tools(R, MM, client=FakeClient(), router=FakeRouter(), engines={"tts": FakeTts(), "asr": FakeAsr([]), "vision": FakeVision({}),
                                                                                     "imagegen": FakeImageGen()})
    assert "generate_image" in with_img


def test_file_values_reads_text_and_passes_other_files_by_path(tmp_path):
    t, i = tmp_path / "f1_a.txt", tmp_path / "f2_b.png"
    t.write_text("héllo")
    i.write_bytes(b"x")
    files = [SimpleNamespace(id="f1", kind="text", mime="text/plain", name="a.txt", path=t, meta={}),
             SimpleNamespace(id="f2", kind="image", mime="image/png", name="b.png", path=i, meta={"width": 4})]
    v = file_values(files)
    assert v["f1"].text == "héllo" and v["f1"].type == "text" and v["f2"].type == "image" and v["f2"].text is None
    assert v["f2"].meta["mime"] == "image/png" and v["f2"].meta["width"] == 4


def test_document_question_flows_through_planner_and_runner(tmp_path):
    t = tmp_path / "notes.txt"
    t.write_text("The vault code is 4417.")
    files = [SimpleNamespace(id="f1", kind="text", mime="text/plain", name="notes.txt", path=t, meta={})]
    plan, errs = check(rule_plan("What is the vault code?", [FileFact("f1", "text")], R), R, {"f1": "text"})
    assert not errs and [n.tool for n in plan.nodes] == ["extract_document", "answer_text"]
    c = FakeClient()
    tools = build_tools(R, MM, client=c, router=FakeRouter(), engines={"tts": FakeTts(), "asr": FakeAsr([]), "vision": FakeVision({})})
    res = GraphRunner(R, tools, Tracker()).run(plan, file_values(files), ctx(tmp_path))
    assert res.ok and res.outputs[0].text == "The answer." and "vault code is 4417" in c.calls[0][1]


@needs_ffmpeg
@pytest.mark.parametrize("newer_ffmpeg", [False, True])
def test_contact_sheet_survives_a_video_shorter_than_one_frame_interval(tmp_path, monkeypatch, newer_ffmpeg):
    """Older ffmpeg exits 0 with no file when a seek lands past the end; newer ffmpeg exits non-zero. Both must fall back."""
    tiny = tmp_path / "tiny.mp4"
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=duration=0.1:size=64x48:rate=10",
                    "-pix_fmt", "yuv420p", str(tiny)], check=True)
    real_run = subprocess.run

    def fake_run(cmd, *a, **kw):
        if cmd[0] == "ffmpeg" and cmd[cmd.index("-ss") + 1] != "0.000":          # any seek beyond the first frame finds nothing
            return subprocess.CompletedProcess(cmd, 1 if newer_ffmpeg else 0, "",
                                               "Nothing was written into output file, because at least one of its streams received no packets.")
        return real_run(cmd, *a, **kw)
    monkeypatch.setattr(subprocess, "run", fake_run)
    r = run_tool(make_video_contact_sheet(R["video_contact_sheet"]), [Value("video", path=tiny, meta={"duration": 0.1})],
                 {"frames": 9}, tmp_path=tmp_path)
    assert r.value.type == "image" and r.meta["frames"] == 1                       # the first frame, once, not nine copies


@needs_ffmpeg
def test_contact_sheet_reports_the_ffmpeg_reason_when_no_frame_can_be_read(tmp_path):
    junk = tmp_path / "junk.mp4"
    junk.write_bytes(b"not a video at all")
    with pytest.raises(ToolError, match="no frames could be read"):
        run_tool(make_video_contact_sheet(R["video_contact_sheet"]), [Value("video", path=junk, meta={"duration": 3.0})],
                 {"frames": 4}, tmp_path=tmp_path)


# ---- audio decoding and the Whisper engine (regression: PyAV 'metadata_errors' TypeError) ---------------------------------
def tone_wav(path, seconds=1.0, rate=16000, channels=1):
    import numpy as np
    t = np.arange(int(rate * seconds)) / rate
    pcm = (np.sin(2 * np.pi * 440 * t) * 0.5 * 32767).astype("<i2")
    if channels == 2:
        pcm = np.repeat(pcm, 2)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm.tobytes())
    return path


@needs_ffmpeg
def test_load_audio_returns_16k_mono_float_samples_whatever_the_input(tmp_path):
    import numpy as np
    from neuroroute.multimodal.tools.asr import load_audio
    a = load_audio(tone_wav(tmp_path / "a.wav", 1.0))
    assert a.dtype == np.float32 and 15900 <= len(a) <= 16100 and 0.3 < np.abs(a).max() <= 1.0
    b = load_audio(tone_wav(tmp_path / "b.wav", 0.5, rate=44100, channels=2))          # resampled and mixed down
    assert 7900 <= len(b) <= 8100
    cut = load_audio(tone_wav(tmp_path / "c.wav", 3.0), max_seconds=1.0)
    assert len(cut) <= 16100
    junk = tmp_path / "junk.wav"
    junk.write_bytes(b"not audio")
    for bad in (junk, tmp_path / "missing.wav"):
        with pytest.raises(ToolError, match="could not decode"):
            load_audio(bad)


def test_whisper_engine_hands_samples_to_whisper_and_loads_offline_first(tmp_path, monkeypatch):
    import sys
    import numpy as np
    from neuroroute.multimodal.tools import asr as asr_mod
    built, got = [], []

    class FakeModel:
        def __init__(self, size, local_files_only=None, **kw):
            built.append((size, local_files_only, kw["download_root"]))
            if local_files_only and size == "small":
                raise OSError("not downloaded yet")

        def transcribe(self, audio, **kw):
            got.append((type(audio), getattr(audio, "dtype", None), kw))
            segs = [SimpleNamespace(start=0.0, end=2.0, avg_logprob=-0.1, no_speech_prob=0.01, text=" hello there ")]
            return iter(segs), SimpleNamespace(language="en", duration=2.0)
    monkeypatch.setitem(sys.modules, "faster_whisper", SimpleNamespace(WhisperModel=FakeModel))
    monkeypatch.setattr(asr_mod, "load_audio", lambda path, max_seconds=1800.0, timeout=120.0: np.zeros(32000, dtype="float32"))
    eng = asr_mod.FasterWhisperEngine(tmp_path, "cpu", "int8")
    r = eng.transcribe(tmp_path / "x.wav", "small", "en")
    assert r.text == "hello there" and r.language == "en" and r.duration == 2.0 and r.segments[0]["avg_logprob"] == -0.1
    assert got[0][0] is np.ndarray and got[0][1] == np.float32               # samples, never a path (that is what PyAV broke)
    assert [b[:2] for b in built] == [("small", True), ("small", False)]       # offline first, then allowed to download
    assert built[0][2] == str(tmp_path / "whisper")
    eng.transcribe(tmp_path / "x.wav", "small")
    assert len(built) == 2                                                     # the model is kept, not reloaded
    eng2 = asr_mod.FasterWhisperEngine(tmp_path)
    eng2.transcribe(tmp_path / "x.wav", "base.en")
    assert [b[:2] for b in built][2:] == [("base.en", True)]                  # already downloaded: no second attempt


def test_a_failed_node_row_shows_the_real_error_not_just_the_word_error(tmp_path):
    def bad(c, i, p, v):
        raise ToolError("model qwen3-vl:4b is not installed; run: ollama pull qwen3-vl:4b")
    plan = Plan([Node("n1", "describe_image", ["file:f1"], {}), Node("n2", "combine", ["n1"], {})], ["n2"])
    tools = {"describe_image": Tool(R["describe_image"], bad), "combine": Tool(R["combine"], lambda *a: None)}
    res = GraphRunner(R, tools, Tracker()).run(plan, {"f1": Value("image", path=tmp_path / "x.png")}, ctx(tmp_path))
    rows = res.rows()
    assert "ollama pull qwen3-vl:4b" in rows[0]["why it stopped"] and rows[1]["why it stopped"] == "upstream_failed"


def test_ollama_vision_retries_an_empty_answer_once_with_a_bigger_budget(tmp_path, monkeypatch):
    from PIL import Image
    img = tmp_path / "i.png"
    Image.new("RGB", (8, 8)).save(img)
    v = OllamaVision("http://x", "m", num_predict=100)
    sent = []

    def empty_then_text(b):
        sent.append(b["options"]["num_predict"])
        if len(sent) == 1:
            return {"message": {"content": "", "thinking": "let me look..."}, "done_reason": "length", "eval_count": 100}
        return {"message": {"content": "Colour bars and a clock."}, "eval_count": 7}
    monkeypatch.setattr(v, "_post", empty_then_text)
    assert v.ask(img, "q")["message"]["content"] == "Colour bars and a clock." and sent == [100, 300]

    sent.clear()
    monkeypatch.setattr(v, "_post", lambda b: (sent.append(1), {"message": {"content": "fine"}})[1])
    v.ask(img, "q")
    assert sent == [1]                                                           # a good first answer is never re-asked


def test_empty_vision_answer_reports_why_in_the_error(tmp_path):
    eng = FakeVision({"message": {"content": "<think>x</think>", "thinking": "a" * 50}, "done_reason": "length", "eval_count": 300})
    with pytest.raises(ToolError, match=r"done_reason=length.*300 tokens.*50 chars"):
        run_tool(make_describe_image(R["describe_image"], eng), [Value("image", path=tmp_path / "x.png")], {}, tmp_path=tmp_path)


# ---- audio_effect ---------------------------------------------------------------------------------------------------------------
def dominant_hz(path) -> float:
    import numpy as np
    with wave.open(str(path), "rb") as w:
        sr, x = w.getframerate(), np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(float)
    spec = np.abs(np.fft.rfft(x * np.hanning(len(x))))
    return float(np.argmax(spec) * sr / len(x))


@needs_ffmpeg
@pytest.mark.parametrize("effect,pitch_ratio,length_ratio", [
    ("deep", 0.8, 1.0), ("high", 1.3, 1.0), ("chipmunk", 1.7, 1.0), ("monkey", 1.5, 0.8), ("slow", 1.0, 1.333), ("fast", 1.0, 0.714),
])
def test_audio_effect_changes_pitch_and_pace_as_named(tmp_path, effect, pitch_ratio, length_ratio):
    from neuroroute.multimodal.tools.audiofx import make_audio_effect
    src = tmp_path / "tone.wav"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "sine=frequency=300:duration=2", "-ar", "24000", "-ac", "1", str(src)], check=True)
    tool = make_audio_effect(R["audio_effect"])
    r = run_tool(tool, [Value("audio", path=src)], {"effect": effect}, tmp_path=tmp_path)
    assert r.value.type == "audio" and r.value.path.exists() and r.model == f"ffmpeg:{effect}"
    assert dominant_hz(r.value.path) == pytest.approx(300 * pitch_ratio, rel=0.06)
    assert r.value.meta["duration"] == pytest.approx(2.0 * length_ratio, rel=0.06)
    assert ("note" in r.value.meta) == (effect == "monkey")                      # the approximation is labelled


@needs_ffmpeg
def test_every_audio_effect_runs_and_bad_input_is_a_clean_error(tmp_path):
    from neuroroute.multimodal.tools.audiofx import EFFECTS, make_audio_effect
    from neuroroute.multimodal.registry import default_registry
    assert set(EFFECTS) == set(R["audio_effect"].params[0].choices)
    src = tmp_path / "tone.wav"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "sine=frequency=200:duration=1", "-ar", "16000", "-ac", "1", str(src)], check=True)
    tool = make_audio_effect(R["audio_effect"])
    for e in EFFECTS:
        assert run_tool(tool, [Value("audio", path=src)], {"effect": e}, tmp_path=tmp_path).value.path.exists()
    junk = tmp_path / "junk.wav"
    junk.write_bytes(b"nope")
    with pytest.raises(ToolError):
        run_tool(tool, [Value("audio", path=junk)], {"effect": "robot"}, tmp_path=tmp_path)
    silent = tmp_path / "silent.wav"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono", "-t", "1", str(silent)], check=True)
    with pytest.raises(ToolError, match="silence"):
        run_tool(tool, [Value("audio", path=silent)], {"effect": "deep"}, tmp_path=tmp_path)


@needs_ffmpeg
def test_speak_then_effect_runs_through_the_whole_pipeline(tmp_path):
    from neuroroute.multimodal.pipeline import run_request
    from test_pipeline import system
    out = run_request(system(), 'Say "good morning" in a deep robot voice', [], tmp_path)
    assert out.ok and [n.tool for n in out.job.nodes] == ["literal_text", "speak", "audio_effect", "audio_effect"]
    assert out.job.outputs[0].path.exists() and out.caveats == []
    monkey = run_request(system(), "say how are you but as a monkey", [], tmp_path)
    assert monkey.ok and len(monkey.caveats) == 1 and "approximation" in monkey.caveats[0] and "not everything" in monkey.message


# ---- generate_image ----------------------------------------------------------------------------------------------------------------
from neuroroute.multimodal.tools.imagegen import make_generate_image  # noqa: E402


def test_generate_image_makes_a_png_from_the_description(tmp_path):
    from PIL import Image
    eng = FakeImageGen()
    tool = make_generate_image(R["generate_image"], eng, steps=2, size=64)
    res = tool.run(ToolContext(tmp_path), [], {"prompt": "  two   monkeys on a branch "}, "seed1")
    assert res.value.type == "image" and Image.open(res.value.path).size == (64, 64) and res.value.path.suffix == ".png"
    assert eng.calls == [("two monkeys on a branch", 7, 2, 64)] and res.value.meta["prompt"] == "two monkeys on a branch" and res.model == "sd-turbo"
    assert tool.verify(ToolContext(tmp_path), [], {}, res.value) >= 0.5                    # a real picture passes the check


@pytest.mark.parametrize("prompt", ["a nude woman", "NSFW anime", "a deepfake of a politician", "a teenage girl, naked on a beach", "  "])
def test_generate_image_refuses_what_it_will_not_make_and_empty_prompts(tmp_path, prompt):
    eng = FakeImageGen()
    with pytest.raises(ToolError):
        make_generate_image(R["generate_image"], eng, 2, 64).run(ToolContext(tmp_path), [], {"prompt": prompt}, "seed1")
    assert eng.calls == []                                                                  # nothing was generated


def test_a_blank_picture_is_retried_with_another_seed_and_the_better_one_is_kept(tmp_path):
    from neuroroute.multimodal.runner import GraphRunner
    from neuroroute.multimodal.graph import Node, Plan
    eng = FakeImageGen(blank_first=1)
    runner = GraphRunner(R, {"generate_image": make_generate_image(R["generate_image"], eng, 2, 64)}, max_escalations=1)
    res = runner.run(Plan([Node("n1", "generate_image", [], {"prompt": "a cat"})], ["n1"]), {}, ToolContext(tmp_path))
    n = res.nodes[0]
    assert res.ok and n.status == "passed" and n.variant == "seed2" and [a["variant"] for a in n.attempts] == ["seed1", "seed2"]
    assert eng.calls[0][1] == 7 and eng.calls[1][1] == 1234 and (n.attempts[0]["score"] or 0) < 0.5 <= (n.score or 0)


def test_combine_labels_each_piece_by_where_it_came_from(tmp_path):
    c = FakeClient()
    tool = make_combine(R["combine"], c)
    ins = [Value("text", text="a test pattern", meta={"origin": "describe_image"}), Value("text", text="the quick brown fox", meta={"origin": "transcribe"})]
    run_tool(tool, ins, {"instruction": "Describe the video."}, tmp_path=tmp_path)
    prompt = c.calls[0][1]
    assert "<<<FILE DATA [1] (what was seen (picture description))" in prompt and "<<<FILE DATA [2] (what was said (speech transcript))" in prompt


def test_the_runner_stamps_every_value_with_the_tool_that_made_it(tmp_path):
    from neuroroute.multimodal.runner import GraphRunner
    from neuroroute.multimodal.graph import Node, Plan
    runner = GraphRunner(R, {"literal_text": Tool(R["literal_text"], lambda ctx, ins, p, v: ToolResult(Value("text", text=p["text"]), latency_ms=0.0))})
    res = runner.run(Plan([Node("n1", "literal_text", [], {"text": "hi"})], ["n1"]), {}, ToolContext(tmp_path))
    assert res.outputs[0].meta["origin"] == "literal_text"


def test_ollama_models_are_unloaded_before_a_picture_and_the_tool_reports_it(tmp_path, monkeypatch):
    import json as _json
    import urllib.request as ur
    from neuroroute.multimodal.tools import imagegen as ig
    sent = []

    class Resp:
        def __init__(self, body=b"{}"): self.body = body
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def read(self): return self.body

    def fake_urlopen(req, timeout=None):
        url = req if isinstance(req, str) else req.full_url
        if url.endswith("/api/ps"):
            return Resp(_json.dumps({"models": [{"name": "qwen3:4b"}, {"name": "qwen3-vl:4b-instruct"}]}).encode())
        sent.append(_json.loads(req.data))
        return Resp()
    monkeypatch.setattr(ur, "urlopen", fake_urlopen)
    assert ig.unload_ollama_models("http://x:1/") == ["qwen3:4b", "qwen3-vl:4b-instruct"]
    assert sent == [{"model": "qwen3:4b", "keep_alive": 0}, {"model": "qwen3-vl:4b-instruct", "keep_alive": 0}]
    monkeypatch.setattr(ur, "urlopen", lambda *a, **k: (_ for _ in ()).throw(OSError("down")))
    assert ig.unload_ollama_models("http://x:1") == []                                  # Ollama not running: nothing to free, no crash

    order = []
    eng = FakeImageGen()
    real = eng.generate
    eng.generate = lambda *a: (order.append("draw"), real(*a))[1]
    tool = make_generate_image(R["generate_image"], eng, 2, 64, before=lambda: (order.append("free"), ["qwen3:4b"])[1])
    res = tool.run(ToolContext(tmp_path), [], {"prompt": "a cat"}, "seed1")
    assert order == ["free", "draw"] and res.meta["unloaded"] == ["qwen3:4b"]            # memory is freed first


def test_the_image_engine_retries_once_with_the_smallest_memory_setting_when_the_gpu_is_full(tmp_path):
    from neuroroute.multimodal.tools.imagegen import DiffusersImageEngine
    (tmp_path / "sd-turbo").mkdir()
    (tmp_path / "sd-turbo" / "model_index.json").write_text("{}")

    class Eng(DiffusersImageEngine):
        def __init__(self, *a, fail_times=1, **k):
            super().__init__(*a, **k)
            self.fail, self.log = fail_times, []

        def _build(self): self.log.append(("build", self.mode)); return object()
        def _run(self, pipe, prompt, seed, steps, size):
            self.log.append(("run", self.mode))
            if self.fail > 0:
                self.fail -= 1
                raise RuntimeError("CUDA out of memory. Tried to allocate 20.00 MiB")
            return "picture"
        def _free_gpu(self): self._pipe = None
        def _free_gpu_cache(self): pass

    e = Eng(tmp_path, offload=True)
    assert e.generate("a cat", 1, 2, 64) == "picture"
    assert e.log == [("build", "model"), ("run", "model"), ("build", "sequential"), ("run", "sequential")]
    stuck = Eng(tmp_path, offload=True, fail_times=5)
    with pytest.raises(ToolError, match="smallest setting"):
        stuck.generate("a cat", 1, 2, 64)
    other = Eng(tmp_path, fail_times=0)
    other._run = lambda *a: (_ for _ in ()).throw(ValueError("bad prompt"))
    with pytest.raises(ToolError, match="image generation failed"):                          # only memory errors are retried
        other.generate("a cat", 1, 2, 64)
    missing = Eng(tmp_path / "nowhere")
    with pytest.raises(ToolError, match="fetch_models.py --image"):
        missing.generate("a cat", 1, 2, 64)


def test_a_video_contact_sheet_is_described_as_video_frames_not_one_picture(tmp_path):
    img = tmp_path / "sheet.jpg"
    img.write_bytes(b"x")
    vis = FakeVision({"message": {"content": "A man waves, then sits."}})
    tool = make_describe_image(R["describe_image"], vis)
    v = Value("image", path=img, meta={"contact_sheet": True, "frames": 9})
    run_tool(tool, [v], {"question": "Describe what happens."}, tmp_path=tmp_path)
    assert "grid of 9 frames taken in order from ONE video" in vis.asked[0] and vis.asked[0].endswith("Describe what happens.")
    plain = FakeVision({"message": {"content": "A cat."}})
    run_tool(make_describe_image(R["describe_image"], plain), [Value("image", path=img)], {"question": "What is it?"}, tmp_path=tmp_path)
    assert plain.asked == ["What is it?"]                                                    # ordinary images are asked as written