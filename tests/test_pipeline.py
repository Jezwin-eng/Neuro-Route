"""run_request end to end with fake engines: upload, plan, run, outcome."""
import io
import wave
import zipfile
from pathlib import Path

import pytest

from neuroroute.multimodal.config import load_mm_config
from neuroroute.multimodal.ingest import MB, Limits
from neuroroute.multimodal.pipeline import build_system, run_request
from neuroroute.multimodal.tools.asr import AsrResult
from test_tools import FakeAsr, FakeClient, FakeRouter, FakeTts, FakeVision, seg

MM = load_mm_config(overrides={"models_dir": "/nonexistent"})


def real_wav(seconds=1) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(b"\x00\x00" * 16000 * seconds)
    return buf.getvalue()


def system(asr=None, **kw):
    return build_system(MM, with_llm=False, client=FakeClient(), router=FakeRouter(), trace_dir=None,
                        engines={"tts": FakeTts(), "asr": asr or FakeAsr([]), "vision": FakeVision(
                            {"message": {"content": "A red square."}, "prompt_eval_count": 5, "eval_count": 3})}, **kw)


def test_say_hello_produces_a_verified_audio_file(tmp_path):
    s = system(FakeAsr([AsrResult("hello world", "en", 1.0, [seg(-0.1)])]))
    out = run_request(s, "Say hello world in a girl voice", [], tmp_path)
    assert out.ok and out.message == "Done." and out.job.outputs[0].type == "audio"
    with wave.open(str(out.job.outputs[0].path)) as w:
        assert w.getnframes() > 0
    assert [n.tool for n in out.plan.nodes] == ["literal_text", "speak"] and out.job.nodes[1].score == 1.0


def test_uploaded_text_file_is_answered_from_its_content(tmp_path):
    s = system()
    out = run_request(s, "What is the code?", [("notes.txt", b"The vault code is 4417.")], tmp_path)
    assert out.ok and out.job.outputs[0].text == "The answer." and out.ingest.files[0].kind == "text"


def test_image_question_goes_to_the_vision_tool(tmp_path):
    from test_ingest import png
    out = run_request(system(), "what colour is it?", [("x.png", png())], tmp_path)
    assert out.ok and out.job.outputs[0].text == "A red square." and [n.tool for n in out.plan.nodes] == ["describe_image"]


def test_a_zip_bomb_is_rejected_but_the_text_question_still_runs(tmp_path):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("b.txt", b"\x00" * (3 * MB))
    s = system()
    s.limits = Limits(max_expanded_bytes=1 * MB)
    out = run_request(s, "What is the capital of France?", [("evil.zip", buf.getvalue())], tmp_path)
    assert out.ok and out.job.outputs[0].text == "Paris" and "bomb" in out.ingest.rejected[0].reason
    assert not out.ingest.files


def test_requests_that_need_a_tool_we_do_not_have_say_so_and_run_nothing(tmp_path):
    from test_ingest import png
    out = run_request(system(), "enhance the image", [("x.png", png())], tmp_path)
    assert out.job is None and out.unavailable == ["enhance_image"] and "not available yet" in out.message and not out.ok


@pytest.mark.parametrize("req,frag", [("", "Type a question"), ("create a video of a cat", "cannot generate video")])
def test_refusals_are_reported_with_a_reason(tmp_path, req, frag):
    out = run_request(system(), req, [], tmp_path)
    assert out.refusal and frag in out.message and out.job is None


def test_a_failing_tool_gives_a_readable_message_not_a_crash(tmp_path):
    class Boom(FakeAsr):
        def transcribe(self, path, size, language=None):
            from neuroroute.multimodal.runner import ToolError
            raise ToolError("Whisper model could not be loaded")
    s = system(Boom([]))
    out = run_request(s, "", [("a.wav", real_wav())], tmp_path)
    assert not out.ok and "Whisper model could not be loaded" in out.message


def test_when_every_upload_is_rejected_the_message_says_why(tmp_path):
    out = run_request(system(), "", [("evil.bin", b"\x00\x01\x02" * 50)], tmp_path)
    assert out.refusal and out.message.startswith("None of the uploaded files could be used: evil.bin (unsupported")